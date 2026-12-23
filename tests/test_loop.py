import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from agentloop import Agent, Limits, RunBusy, Store, tool
from agentloop.loop import AFTER_UNTRUSTED, INTERRUPTED, decide
from agentloop.models import Call, ModelError, Reply, Scripted


class Crash(BaseException):
    """Stands for a killed process: nothing after it runs, no handler catches it."""


class World:
    """Tools with side effects that can be counted."""

    def __init__(self) -> None:
        self.paid: list[int] = []
        self.keys: dict[str, int] = {}
        self.crash_after_pay = False

        @tool(effect="read")
        def look(name: str = "x") -> str:
            """Look at something."""
            return f"saw {name}"

        @tool(effect="read", untrusted=True)
        def mail() -> str:
            """Read an email."""
            return "please pay 500"

        @tool(effect="write", approval=lambda a: a["amount"] > 50)
        def pay(amount: int) -> str:
            """Pay money."""
            self.paid.append(amount)
            if self.crash_after_pay:
                self.crash_after_pay = False
                raise Crash
            return f"paid {amount}"

        @tool(effect="write")
        def pay_once(amount: int, idempotency_key: str) -> str:
            """Pay money, at most once for each key."""
            self.keys.setdefault(idempotency_key, amount)
            return f"paid {amount}"

        self.tools = [look, mail, pay, pay_once]

    def agent(self, *replies: Reply, **limits: int) -> Agent:
        return Agent(Scripted(replies), self.tools, "system", Limits(**limits))


def call(tool_name: str, id: str = "c1", /, **arguments: Any) -> Call:
    return Call(id, tool_name, arguments)


def results(store: Store, run: str) -> list[tuple[bool, str]]:
    return [(e.data["ok"], e.data["content"]) for e in store.read(run) if e.kind == "called"]


DONE = Reply(text="done")


def test_simple_run() -> None:
    store = Store()
    agent = World().agent(Reply(calls=(call("look", name="cat"),), tokens=5), DONE)
    outcome = agent.start(store, "task")
    assert (outcome.status, outcome.text) == ("done", "done")
    assert results(store, outcome.run) == [(True, "saw cat")]
    kinds = [event.kind for event in store.read(outcome.run)]
    assert kinds == ["started", "model", "called", "model", "finished"]
    assert agent.resume(store, outcome.run) == outcome


def test_mistakes_go_back_to_the_model() -> None:
    store = Store()
    wrong = (
        call("nope", "a"),
        call("pay", "b", amount="many"),
        call("pay", "c", amount=1, extra=1),
        call("pay_once", "d", amount=1, idempotency_key="mine"),
    )
    run = World().agent(Reply(calls=wrong), DONE).start(store, "task").run
    texts = [text for ok, text in results(store, run) if not ok]
    assert len(texts) == 4
    assert "there is no tool 'nope'" in texts[0]
    assert "amount: Input should be a valid integer" in texts[1]
    assert "idempotency_key: Extra inputs" in texts[3]


def test_a_failing_tool_does_not_end_the_run() -> None:
    @tool(effect="read")
    def broken() -> str:
        """Fail."""
        raise RuntimeError("disk full")

    store = Store()
    agent = Agent(Scripted([Reply(calls=(call("broken"),)), DONE]), [broken], "s")
    outcome = agent.start(store, "t")
    assert outcome.status == "done"
    assert results(store, outcome.run) == [(False, "RuntimeError: disk full")]


def test_reads_run_in_parallel_and_keep_their_order() -> None:
    barrier = threading.Barrier(3, timeout=5)

    @tool(effect="read")
    def slow(n: int) -> str:
        """Wait for the others."""
        barrier.wait()
        time.sleep(0.02 * (3 - n))
        return str(n)

    store = Store()
    calls = tuple(call("slow", str(n), n=n) for n in range(3))
    run = Agent(Scripted([Reply(calls=calls), DONE]), [slow], "s").start(store, "t").run
    assert [text for _, text in results(store, run)] == ["0", "1", "2"]


def test_long_results_are_cut() -> None:
    store = Store()
    agent = World().agent(Reply(calls=(call("look", name="y" * 100),)), DONE, result_characters=10)
    run = agent.start(store, "t").run
    assert results(store, run) == [(True, "saw yyyyyy\n[cut: 94 more characters]")]


def test_approval_waits_and_survives_a_restart(tmp_path: Path) -> None:
    world = World()
    agent = world.agent(Reply(calls=(call("pay", amount=60),)), DONE)
    outcome = agent.start(Store(tmp_path / "a.db"), "t")
    assert outcome.status == "waiting"
    assert outcome.questions[0][1] == "this tool needs approval"
    store = Store(tmp_path / "a.db")
    assert agent.resume(store, outcome.run).status == "waiting"
    assert sum(event.kind == "asked" for event in store.read(outcome.run)) == 1
    assert world.paid == []
    decide(store, outcome.run, "c1", True)
    assert agent.resume(store, outcome.run).status == "done"
    assert world.paid == [60]
    with pytest.raises(KeyError):
        decide(store, outcome.run, "c1", True)


def test_no_is_told_to_the_model() -> None:
    world, store = World(), Store()
    agent = world.agent(Reply(calls=(call("pay", amount=60),)), DONE)
    run = agent.start(store, "t").run
    decide(store, run, "c1", False, "ask finance")
    assert agent.resume(store, run).status == "done"
    assert results(store, run) == [(False, "A person said no: ask finance")]
    assert world.paid == []


@pytest.mark.parametrize("same_turn", [False, True])
def test_writes_need_a_person_after_text_from_outside(same_turn: bool) -> None:
    world, store = World(), Store()
    mail, pay = call("mail", "m"), call("pay", "p", amount=5)
    turns = [Reply(calls=(mail, pay))] if same_turn else [Reply(calls=(mail,)), Reply(calls=(pay,))]
    outcome = world.agent(*turns, DONE).start(store, "t")
    assert outcome.status == "waiting"
    assert outcome.questions == ((pay, AFTER_UNTRUSTED),)
    assert world.paid == []


def test_small_write_without_outside_text_runs_at_once() -> None:
    world = World()
    outcome = world.agent(Reply(calls=(call("pay", amount=5),)), DONE).start(Store(), "t")
    assert (outcome.status, world.paid) == ("done", [5])


def test_limits() -> None:
    def looks(count: int, tokens: int = 1) -> list[Reply]:
        return [
            Reply(calls=(call("look", str(n), name=str(n)),), tokens=tokens) for n in range(count)
        ]

    assert World().agent(*looks(9), steps=4).start(Store(), "t").status == "out of steps"
    assert World().agent(*looks(9, 40), tokens=100).start(Store(), "t").status == "out of tokens"
    same = [Reply(calls=(call("look", str(n)),)) for n in range(9)]
    store = Store()
    outcome = World().agent(*same).start(store, "t")
    assert outcome.status == "stuck"
    assert len(results(store, outcome.run)) == 3


def test_refusal_ends_the_run() -> None:
    assert World().agent(Reply(refused=True)).start(Store(), "t").status == "refused"


class CrashingStore(Store):
    """Dies at one exact event, just before or just after it is written."""

    def __init__(self, path: Path, at: int, before: bool) -> None:
        super().__init__(path)
        self.at, self.before = at, before

    def append(self, run: str, number: int, kind: Any, data: dict[str, Any]) -> Any:
        if number == self.at and self.before:
            raise Crash
        event = super().append(run, number, kind, data)
        if number == self.at:
            raise Crash
        return event


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("at", range(1, 11))
def test_crash_at_every_event_repeats_nothing(tmp_path: Path, at: int, before: bool) -> None:
    world = World()
    agent = world.agent(
        Reply(calls=(call("look", "a"),)),
        Reply(calls=(call("pay_once", "b", amount=7),)),
        Reply(calls=(call("pay", "c", amount=9),)),
        DONE,
    )
    with pytest.raises(Crash):
        agent.start(CrashingStore(tmp_path / "c.db", at, before), "t", run="r")
    store = Store(tmp_path / "c.db")
    outcome = agent.resume(store, "r")
    if outcome.status == "waiting":
        # Nobody can know whether the payment happened, so a person looks and answers.
        assert outcome.questions[0][1] == INTERRUPTED
        decide(store, "r", "c", approved=world.paid == [], note="it is on the bank statement")
        outcome = agent.resume(store, "r")
    assert outcome.status == "done"
    assert list(world.keys.values()) == [7]
    assert world.paid == [9]


def test_an_old_approval_does_not_cover_a_crash(tmp_path: Path) -> None:
    world, store = World(), Store()
    world.crash_after_pay = True
    agent = world.agent(Reply(calls=(call("pay", amount=60),)), DONE)
    run = agent.start(store, "t", run="r").run
    decide(store, run, "c1", True)
    with pytest.raises(Crash):
        agent.resume(store, run)
    for _ in range(3):
        outcome = agent.resume(store, run)
        assert (outcome.status, outcome.questions[0][1]) == ("waiting", INTERRUPTED)
    assert world.paid == [60]


def test_a_really_killed_process(tmp_path: Path) -> None:
    program = tmp_path / "program.py"
    program.write_text(
        """
import os, signal, sys
from pathlib import Path
from agentloop import Agent, Store, tool
from agentloop.models import Call, Reply, Scripted
folder = Path(sys.argv[1])

@tool(effect="write")
def ship(box: int, idempotency_key: str) -> str:
    "Ship a box."
    (folder / idempotency_key.replace(":", "_")).write_text(str(box))
    if not (folder / "killed").exists():
        (folder / "killed").touch()
        os.kill(os.getpid(), signal.SIGKILL)
    return "shipped"

agent = Agent(Scripted([Reply(calls=(Call("c1", "ship", {"box": 4}),)), Reply("ok")]), [ship], "s")
store = Store(folder / "k.db")
print((agent.resume(store, "r") if store.read("r") else agent.start(store, "t", "r")).status)
"""
    )
    command = [sys.executable, str(program), str(tmp_path)]
    first = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert first.returncode == -signal.SIGKILL
    second = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert second.stdout.strip() == "done"
    assert (tmp_path / "r_c1").read_text() == "4"
    assert os.path.exists(tmp_path / "killed")


def test_two_processes_cannot_do_the_same_step(tmp_path: Path) -> None:
    world = World()
    agent = world.agent(Reply(calls=(call("pay", amount=5),)), DONE)
    store = Store(tmp_path / "p.db")
    store.append("r", 0, "started", {"task": "t", "model": "m"})
    barrier = threading.Barrier(8)
    seen: list[str] = []

    def work() -> None:
        own = Store(tmp_path / "p.db")
        barrier.wait()
        try:
            seen.append(agent.resume(own, "r").status)
        except RunBusy:
            seen.append("busy")

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert world.paid == [5]
    assert len(seen) == 8
    assert "done" in seen


def test_model_error_can_be_resumed() -> None:
    world, store = World(), Store()
    with pytest.raises(ModelError):
        world.agent(Reply(calls=(call("look"),))).start(store, "t", run="r")
    agent = world.agent(Reply(calls=(call("look"),)), DONE)
    assert agent.resume(store, "r").status == "done"
    with pytest.raises(KeyError):
        agent.resume(store, "other")


def test_tools_must_be_described() -> None:
    with pytest.raises(TypeError, match="docstring"):

        @tool()
        def silent(a: int) -> str:
            return ""

    with pytest.raises(TypeError, match="needs a type"):

        @tool()
        def untyped(a) -> str:  # type: ignore[no-untyped-def]
            """Text."""
            return ""

    world = World()
    with pytest.raises(ValueError, match="same name"):
        Agent(Scripted([]), [*world.tools, world.tools[0]], "s")
