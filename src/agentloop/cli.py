"""Command line: run, resume, approve, deny, runs, show, replay."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from .loop import Agent, Outcome, decide
from .models import ModelError, make_model
from .replay import Diverged, replay
from .store import RunBusy, Store
from .view import actions, as_html, as_text


def load_agent(spec: str, model: str | None = None) -> Agent:
    """`package.module:name` or `path/to/file.py:name`."""
    place, _, name = spec.rpartition(":")
    if place.endswith(".py"):
        found = importlib.util.spec_from_file_location(Path(place).stem, place)
        if found is None or found.loader is None or not Path(place).exists():
            raise ValueError(f"cannot load {place}")
        module = importlib.util.module_from_spec(found)
        sys.modules[found.name] = module
        found.loader.exec_module(module)
    else:
        module = importlib.import_module(place)
    agent = getattr(module, name, None)
    if not isinstance(agent, Agent):
        raise ValueError(f"{spec} is not an Agent")
    return replace(agent, model=make_model(model)) if model else agent


def _follow(agent: Agent, store: Store, outcome: Outcome) -> int:
    """Ask the questions here when a person is at the terminal, otherwise say how to answer."""
    while outcome.status == "waiting":
        for call, reason in outcome.questions:
            print(f"\n{call.name} {json.dumps(call.arguments)}\n  Why you are asked: {reason}")
            if not sys.stdin.isatty():
                print(f"  agentloop approve {outcome.run} {call.id}")
                print(f"  agentloop deny {outcome.run} {call.id} --note 'the reason'")
                continue
            answer = input("  Run it? [y/N, or a reason why not] ").strip()
            yes = answer.lower() in {"y", "yes"}
            decide(store, outcome.run, call.id, yes, "" if yes or answer.lower() == "n" else answer)
        if not sys.stdin.isatty():
            print(f"\nrun {outcome.run} is waiting. After the answers: agentloop resume")
            return 3
        outcome = agent.resume(store, outcome.run)
    print(f"\n{outcome.text}\n\nrun {outcome.run}: {outcome.status}")
    done = actions(store.read(outcome.run))
    print("\n  ".join(["Changes that were really made:", *(done or ["none"])]))
    return 0 if outcome.status == "done" else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentloop", description=__doc__)
    parser.add_argument("--db", default="agentloop.db")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("run", "start an agent"),
        ("resume", "continue a run after an answer or a crash"),
        ("replay", "check today's code against a recorded run, without a model"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("agent", help="file.py:name or module:name")
        command.add_argument("task" if name == "run" else "run")
        if name != "replay":
            command.add_argument("--model", help="ollama:NAME or claude")
    for name in ("approve", "deny"):
        command = commands.add_parser(name, help=f"{name} a call that waits")
        command.add_argument("run")
        command.add_argument("call")
        command.add_argument("--note", default="")
    commands.add_parser("runs", help="list all runs")
    show = commands.add_parser("show", help="print a trace")
    show.add_argument("run")
    show.add_argument("--html", type=Path, help="write a web page instead")
    return parser


def _main(args: argparse.Namespace) -> int:
    store = Store(args.db)
    match args.command:
        case "run":
            agent = load_agent(args.agent, args.model)
            return _follow(agent, store, agent.start(store, args.task))
        case "resume":
            agent = load_agent(args.agent, args.model)
            return _follow(agent, store, agent.resume(store, args.run))
        case "approve" | "deny":
            decide(store, args.run, args.call, args.command == "approve", args.note)
            return 0
        case "runs":
            for run, at in store.runs():
                events = store.read(run)
                last = events[-1]
                status = last.data["status"] if last.kind == "finished" else "open"
                print(f"{run}  {at[:19]}  {status:14}  {events[0].data['task'][:60]}")
            return 0
    events = store.read(args.run)
    if not events:
        raise KeyError(f"there is no run {args.run!r}")
    if args.command == "replay":
        print(f"same behavior: {replay(load_agent(args.agent), events)} model calls checked")
    elif args.html:
        args.html.write_text(as_html(args.run, events), "utf-8")
    else:
        print(as_text(events))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _main(_parser().parse_args(argv))
    except Diverged as error:
        print(f"agentloop: different: {error}", file=sys.stderr)
        return 1
    except (ModelError, RunBusy, KeyError, ValueError, ImportError) as error:
        text = error.args[0] if isinstance(error, KeyError) else error
        print(f"agentloop: {text}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
