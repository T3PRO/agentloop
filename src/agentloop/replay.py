"""Run a recorded trace again with today's code: no model, no side effects.

It answers one question: does my change alter what the model sees, or who gets asked? That makes
old traces useful as regression tests.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .loop import INTERRUPTED, Agent, State, decide
from .models import Call, Message, ModelError, Reply
from .store import Event, Store
from .tools import Tool


class Diverged(AssertionError):
    """The code of today behaves differently from the recorded run."""


class _EndOfTrace(Exception):
    pass


class _Recorded:
    name = "recorded"

    def __init__(self, agent: Agent, replies: list[dict[str, Any]]) -> None:
        self.agent = agent
        self.replies = replies
        self.checked = 0

    def reply(self, system: str, messages: list[Message], tools: Sequence[Tool]) -> Reply:
        if self.checked == len(self.replies):
            raise _EndOfTrace
        recorded = self.replies[self.checked]
        now = self.agent.fingerprint(messages)
        if changed := [part for part in now if now[part] != recorded["saw"][part]]:
            raise Diverged(
                f"step {self.checked + 1}: the model would see other {', '.join(changed)}"
            )
        self.checked += 1
        calls = tuple(Call(**call) for call in recorded["calls"])
        return Reply(
            recorded["text"], calls, recorded["tokens"], recorded["refused"], recorded["raw"]
        )


@dataclass
class _Replayer(Agent):
    results: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _execute(self, run: str, state: State, ready: list[tuple[Call, Tool]], add: Any) -> None:
        for call, _ in ready:
            if call.id not in self.results:
                raise _EndOfTrace
            add("called", self.results[call.id])
            if self.results[call.id]["untrusted"]:
                return


def replay(agent: Agent, events: Sequence[Event]) -> int:
    """Raises Diverged at the first difference. Returns how many model replies were checked."""
    recorded = _Recorded(agent, [e.data for e in events if e.kind == "model"])
    results = {e.data["id"]: e.data for e in events if e.kind == "called"}
    # Questions after a crash depend on the moment of the crash, not on the code.
    answers = deque(
        e.data for e in events if e.kind == "decided" and e.data["about"] != INTERRUPTED
    )
    last = events[-1]
    # A run that was killed has no end to compare with.
    end = {"finished": last.data.get("status"), "asked": "waiting"}.get(last.kind)
    copy = _Replayer(recorded, agent.tools, agent.system, agent.limits, results)
    store = Store()
    try:
        outcome = copy.start(store, events[0].data["task"], "replay")
        while outcome.status == "waiting" and answers:
            answer = answers.popleft()
            try:
                decide(store, "replay", answer["id"], answer["approved"], answer["note"])
            except KeyError:
                raise Diverged(f"nobody is asked about call {answer['id']} any more") from None
            outcome = copy.resume(store, "replay")
    except (_EndOfTrace, ModelError):
        outcome = None
    if answers:
        raise Diverged(f"nobody is asked about call {answers[0]['id']} any more")
    if outcome and end and outcome.status != end:
        asked = ", ".join(call.name for call, _ in outcome.questions)
        detail = f" for approval of {asked}" if asked else ""
        raise Diverged(f"the run now ends as {outcome.status!r}{detail}, before it was {end!r}")
    return recorded.checked
