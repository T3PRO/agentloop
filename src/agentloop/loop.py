"""The loop. Each round reads the log, does the next step, and writes it down.

There is no other memory, so a run that was killed at any point continues from its log.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from uuid import uuid4

from .models import Call, Message, Model
from .store import Event, Kind, Store
from .tools import BadCall, Tool

INTERRUPTED = "the process stopped during this call, so it may or may not have happened"
AFTER_UNTRUSTED = "the agent has read text from outside, which may try to steer it"
Status = Literal["done", "waiting", "refused", "out of steps", "out of tokens", "stuck"]


@dataclass(frozen=True)
class Limits:
    steps: int = 12
    tokens: int = 100_000
    same_call: int = 3
    result_characters: int = 8_000


@dataclass(frozen=True)
class Outcome:
    run: str
    status: Status
    text: str = ""
    questions: tuple[tuple[Call, str], ...] = ()


@dataclass
class State:
    """What the log says."""

    messages: list[Message] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    asked: dict[str, str] = field(default_factory=dict)
    decided: dict[str, dict[str, Any]] = field(default_factory=dict)
    calling: set[str] = field(default_factory=set)
    history: list[tuple[str, str]] = field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    untrusted: bool = False
    ending: dict[str, str] | None = None
    finished: dict[str, Any] | None = None

    @classmethod
    def read(cls, events: Sequence[Event]) -> State:
        state = cls()
        for event in events:
            state._add(event)
        return state

    def _add(self, event: Event) -> None:
        data = event.data
        match event.kind:
            case "started":
                self.messages.append({"role": "user", "text": data["task"]})
            case "model":
                self.steps += 1
                self.tokens += data["tokens"]
                self.calls = [Call(**call) for call in data["calls"]]
                self.results = {}
                if data["refused"]:
                    self.ending = {"status": "refused", "text": ""}
                elif not self.calls:
                    self.ending = {"status": "done", "text": data["text"]}
                self.history += [
                    (c.name, json.dumps(c.arguments, sort_keys=True)) for c in self.calls
                ]
                self.messages.append(
                    {
                        "role": "assistant",
                        "text": data["text"],
                        "calls": data["calls"],
                        "raw": data["raw"],
                    }
                )
            case "asked":
                self.asked[data["id"]] = data["reason"]
            case "decided":
                self.decided[data["id"]] = data
            case "calling":
                self.calling.add(data["id"])
                if not data["repeatable"]:
                    # An approval covers one attempt. After a crash, a person has to look again.
                    self.decided.pop(data["id"], None)
                    self.asked.pop(data["id"], None)
            case "called":
                self.results[data["id"]] = data
                self.untrusted |= data["untrusted"]
                if self.calls and len(self.results) == len(self.calls):
                    ordered = [self.results[call.id] for call in self.calls]
                    keys = ("id", "name", "ok", "content")
                    results = [{key: result[key] for key in keys} for result in ordered]
                    self.messages.append({"role": "tool", "results": results})
            case "finished":
                self.finished = data

    @property
    def open_calls(self) -> list[Call]:
        return [call for call in self.calls if call.id not in self.results]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class Agent:
    model: Model
    tools: Sequence[Tool]
    system: str
    limits: Limits = Limits()

    def __post_init__(self) -> None:
        self._tools = {tool.name: tool for tool in self.tools}
        if len(self._tools) != len(self.tools):
            raise ValueError("two tools have the same name")

    def start(self, store: Store, task: str, run: str | None = None) -> Outcome:
        run = run or uuid4().hex[:8]
        store.append(run, 0, "started", {"task": task, "model": self.model.name})
        return self.resume(store, run)

    def resume(self, store: Store, run: str) -> Outcome:
        """Continue until the run is finished or a person has to decide."""
        events = store.read(run)
        if not events:
            raise KeyError(f"there is no run {run!r}")

        def add(kind: Kind, data: dict[str, Any]) -> None:
            events.append(store.append(run, len(events), kind, data))

        while True:
            state = State.read(events)
            if state.finished:
                return Outcome(run, state.finished["status"], state.finished["text"])
            if state.open_calls:
                if questions := self._work(run, state, add):
                    return Outcome(run, "waiting", questions=tuple(questions))
                continue
            if ending := state.ending or self._must_stop(state):
                add("finished", ending)
                continue
            started = time.perf_counter()
            reply = self.model.reply(self.system, state.messages, self.tools)
            add(
                "model",
                {
                    "text": reply.text,
                    "calls": [asdict(call) for call in reply.calls],
                    "raw": reply.raw,
                    "tokens": reply.tokens,
                    "refused": reply.refused,
                    "milliseconds": _since(started),
                    "saw": self.fingerprint(state.messages),
                },
            )

    def fingerprint(self, messages: list[Message]) -> dict[str, str]:
        """Short hashes of what the model saw, to notice changes when a run is replayed."""
        plain = [{k: v for k, v in message.items() if k != "raw"} for message in messages]
        tools = [[tool.name, tool.description, tool.schema] for tool in self.tools]
        return {"system": digest(self.system), "tools": digest(tools), "messages": digest(plain)}

    def _must_stop(self, state: State) -> dict[str, str] | None:
        last = state.history[-self.limits.same_call :]
        status: Status
        if state.steps >= self.limits.steps:
            status = "out of steps"
        elif state.tokens >= self.limits.tokens:
            status = "out of tokens"
        elif len(last) == self.limits.same_call and len(set(last)) == 1:
            status = "stuck"
        else:
            return None
        return {"status": status, "text": ""}

    def _work(self, run: str, state: State, add: Any) -> list[tuple[Call, str]]:
        """Run the open calls. Returns the questions that a person has to answer first."""
        ready: list[tuple[Call, Tool]] = []
        questions = []
        for call in state.open_calls:
            tool = self._tools.get(call.name)
            try:
                if tool is None:
                    raise BadCall(f"there is no tool {call.name!r}: use {', '.join(self._tools)}")
                arguments = tool.check(call.arguments)
            except BadCall as error:
                add("called", _result(call, False, str(error)))
                continue
            reason = self._needs_person(tool, arguments, call, state)
            decision = state.decided.get(call.id)
            if reason and (decision is None or decision["about"] != reason):
                if state.asked.get(call.id) != reason:
                    add("asked", {"id": call.id, "reason": reason})
                questions.append((call, reason))
            elif reason and decision and not decision["approved"]:
                note = decision["note"] or "no reason given"
                add("called", _result(call, False, f"A person said no: {note}"))
            else:
                ready.append((call, tool))
        if questions:
            return questions
        self._execute(run, state, ready, add)
        return []

    def _needs_person(
        self, tool: Tool, arguments: dict[str, Any], call: Call, state: State
    ) -> str | None:
        if tool.effect == "read":
            return "this tool needs approval" if tool.approval(arguments) else None
        if call.id in state.calling and not tool.takes_key:
            return INTERRUPTED
        if tool.approval(arguments):
            return "this tool needs approval"
        return AFTER_UNTRUSTED if state.untrusted else None

    def _execute(self, run: str, state: State, ready: list[tuple[Call, Tool]], add: Any) -> None:
        def execute(call: Call, tool: Tool) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                content, ok = tool.run(call.arguments, f"{run}:{call.id}"), True
            except Exception as error:
                content, ok = f"{type(error).__name__}: {error}", False
            limit = self.limits.result_characters
            if len(content) > limit:
                content = f"{content[:limit]}\n[cut: {len(content) - limit} more characters]"
            result = _result(call, ok, content)
            return {**result, "untrusted": tool.untrusted, "milliseconds": _since(started)}

        reads = [(call, tool) for call, tool in ready if tool.effect == "read"]
        if reads:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for result in pool.map(lambda pair: execute(*pair), reads):
                    add("called", result)
        if any(tool.untrusted for _, tool in reads):
            return  # The next round decides again whether the writes of this turn need a person.
        for call, tool in ready:
            if tool.effect == "write":
                add("calling", {"id": call.id, "repeatable": tool.takes_key})
                add("called", execute(call, tool))
                if tool.untrusted:
                    return


def _since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _result(call: Call, ok: bool, content: str) -> dict[str, Any]:
    fixed = {"untrusted": False, "milliseconds": 0}
    return {"id": call.id, "name": call.name, "ok": ok, "content": content, **fixed}


def decide(store: Store, run: str, call_id: str, approved: bool, note: str = "") -> None:
    """Answer a question of the agent. The run continues with `resume`."""
    events = store.read(run)
    state = State.read(events)
    if call_id not in state.asked or call_id in state.results:
        raise KeyError(f"run {run!r} has no open question about {call_id!r}")
    data = {"id": call_id, "approved": approved, "note": note, "about": state.asked[call_id]}
    store.append(run, len(events), "decided", data)
