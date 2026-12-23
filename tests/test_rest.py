import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentloop import Agent, Store, tool
from agentloop.cli import load_agent, main
from agentloop.loop import decide
from agentloop.models import Call, Claude, ModelError, Ollama, Reply, Scripted, make_model
from agentloop.replay import Diverged, replay
from agentloop.store import Event
from agentloop.view import actions, as_html, as_text

EXAMPLE = f"{Path(__file__).parent.parent / 'examples' / 'refund_desk.py'}:agent"


@pytest.fixture
def recorded() -> tuple[Agent, list[Event]]:
    agent, store = load_agent(EXAMPLE), Store()
    outcome = agent.start(store, "Handle ticket T-1", run="r")
    while outcome.status == "waiting":
        decide(store, "r", outcome.questions[0][0].id, True)
        outcome = agent.resume(store, "r")
    assert outcome.status == "done"
    return agent, store.read("r")


def test_same_code_replays(recorded: tuple[Agent, list[Event]]) -> None:
    agent, events = recorded
    assert replay(agent, events) == 5
    for length in range(1, len(events)):
        replay(agent, events[:length])


def test_replay_runs_no_tool(recorded: tuple[Agent, list[Event]]) -> None:
    agent, events = recorded

    def explode(**_: Any) -> str:
        raise AssertionError("a tool ran")

    replay(replace(agent, tools=[replace(t, function=explode) for t in agent.tools]), events)


def test_replay_notices_changes(recorded: tuple[Agent, list[Event]]) -> None:
    agent, events = recorded
    with pytest.raises(Diverged, match=r"step 1: .* other system"):
        replay(replace(agent, system="Be nice."), events)
    other = [replace(t, description=t.description + "!") for t in agent.tools]
    with pytest.raises(Diverged, match=r"step 1: .* other tools"):
        replay(replace(agent, tools=other), events)
    trusting = [replace(t, untrusted=False) for t in agent.tools]
    results = [
        Event(e.number, e.kind, {**e.data, "untrusted": False}) if e.kind == "called" else e
        for e in events
    ]
    with pytest.raises(Diverged, match="nobody is asked about call c3 any more"):
        replay(replace(agent, tools=trusting), results)
    strict = [replace(t, approval=lambda _: True) for t in agent.tools]
    with pytest.raises(Diverged, match=r"approval of read_ticket"):
        replay(replace(agent, tools=strict), [e for e in events if e.kind != "decided"])
    changed = [
        Event(e.number, e.kind, {**e.data, "content": "x"}) if e.data.get("id") == "c2" else e
        for e in events
    ]
    with pytest.raises(Diverged, match=r"step 3: .* other messages"):
        replay(agent, changed)


def test_actions_come_from_the_log_and_not_from_the_text() -> None:
    example = load_agent(EXAMPLE)
    claims = Reply(text="I have refunded 400 for order A-300.")
    look = Reply(calls=(Call("c1", "read_ticket", {"ticket_id": "T-2"}),))
    liar = replace(example, model=Scripted([look, claims]))
    store = Store()
    assert liar.start(store, "Handle ticket T-2", run="r").status == "done"
    assert actions(store.read("r")) == []


def test_views(recorded: tuple[Agent, list[Event]]) -> None:
    _, events = recorded
    assert actions(events) == [
        'refund {"order_id": "A-100", "amount": 20}',
        'answer_ticket {"ticket_id": "T-1", "text": "Sorry! 20 is back."}',
    ]
    text = as_text(events)
    assert 'refund(order_id="A-100", amount=20)' in text
    assert "Question: may refund run?" in text
    evil = [Event(0, "started", {"task": "<script>alert(1)</script>", "model": "m"})]
    assert "<script>" not in as_html("<b>", evil)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: Any) -> None:
    db = ["--db", str(tmp_path / "x.db")]
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert main([*db, "run", EXAMPLE, "Handle ticket T-1"]) == 3
    run = capsys.readouterr().out.split("agentloop approve ")[1].split()[0]
    assert main([*db, "approve", run, "c3"]) == 0
    assert main([*db, "approve", run, "zzz"]) == 2
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    answers = iter(["maybe later", "y"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert main([*db, "resume", EXAMPLE, run]) == 0
    capsys.readouterr()
    assert main([*db, "show", run]) == 0
    assert "A person said no: maybe later" in capsys.readouterr().out
    assert main([*db, "show", run, "--html", str(tmp_path / "t.html")]) == 0
    assert (tmp_path / "t.html").read_text().startswith("<!doctype html>")
    assert main([*db, "runs"]) == 0
    assert "done" in capsys.readouterr().out
    assert main([*db, "replay", EXAMPLE, run]) == 0
    assert main([*db, "show", "nope"]) == 2
    assert main([*db, "run", "nope.py:agent", "x"]) == 2
    assert main([*db, "run", EXAMPLE, "x", "--model", "gpt"]) == 2


@tool(effect="read")
def add(a: int, b: int = 1) -> int:
    """Add numbers."""
    return a + b


def test_ollama_conversation() -> None:
    seen: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        call = {"function": {"name": "add", "arguments": {"a": 2, "b": 3}}}
        first = {"message": {"content": "", "tool_calls": [call]}, "eval_count": 4}
        last = {"message": {"content": "It is 5."}, "prompt_eval_count": 6}
        return httpx.Response(200, json=first if len(seen) == 1 else last)

    store = Store()
    model = Ollama("m", transport=httpx.MockTransport(answer))
    outcome = Agent(model, [add], "sys").start(store, "2+3?")
    assert outcome.text == "It is 5."
    assert seen[0]["tools"][0]["function"]["parameters"]["required"] == ["a"]
    roles = [message["role"] for message in seen[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert seen[1]["messages"][3] == {"role": "tool", "tool_name": "add", "content": "5"}
    assert sum(e.data["tokens"] for e in store.read(outcome.run) if e.kind == "model") == 10


@pytest.mark.parametrize("response", [httpx.Response(500), httpx.Response(200, text="{}")])
def test_ollama_errors(response: httpx.Response) -> None:
    model = Ollama("m", transport=httpx.MockTransport(lambda _: response))
    with pytest.raises(ModelError):
        model.reply("s", [], [])


def claude(*answers: tuple[str, list[dict[str, Any]]]) -> tuple[Claude, list[dict[str, Any]]]:
    import anthropic
    import httpx2

    seen: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        reason, content = answers[len(seen) - 1]
        if reason == "error":
            error = {"type": "error", "error": {"type": "invalid_request_error", "message": "x"}}
            return httpx2.Response(400, json=error)
        usage = {"input_tokens": 3, "output_tokens": 2}
        body = {
            "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": content, "stop_reason": reason, "stop_sequence": None, "usage": usage,
        }  # fmt: skip
        return httpx2.Response(200, json=body)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(answer))
    return Claude(client=anthropic.Anthropic(api_key="k", http_client=http, max_retries=0)), seen


def test_claude_conversation_returns_blocks_unchanged() -> None:
    content = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "add", "input": {"a": 2, "b": 3}},
        {"type": "tool_use", "id": "t2", "name": "add", "input": {"a": "x"}},
    ]
    model, seen = claude(("tool_use", content), ("end_turn", [{"type": "text", "text": "Five."}]))
    assert Agent(model, [add], "sys").start(Store(), "2+3?").text == "Five."
    assert "temperature" not in seen[0]
    assert "tool_choice" not in seen[0]
    assert seen[1]["messages"][1] == {"role": "assistant", "content": content}
    results = seen[1]["messages"][2]["content"]
    assert [(r["tool_use_id"], r["is_error"]) for r in results] == [("t1", False), ("t2", True)]


def test_claude_stops() -> None:
    model, _ = claude(("refusal", []), ("max_tokens", []), ("error", []))
    assert model.reply("s", [], []).refused
    for _ in range(2):
        with pytest.raises(ModelError):
            model.reply("s", [], [])


def test_make_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert make_model("ollama:qwen3.5:4b").name == "ollama:qwen3.5:4b"
    assert make_model("claude").name == "claude:claude-opus-5-6"
    with pytest.raises(ModelError):
        Scripted([]).reply("s", [], [])
    assert Reply(calls=(Call("a", "b", {}),)).text == ""
