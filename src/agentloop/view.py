"""Show a trace as text or as one HTML file."""

from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape

from .store import Event

STYLE = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2430;--soft:#667085;--line:#dfe3ea;--model:#3b5bdb;
--tool:#0b7a75;--ask:#b45309;--bad:#b42318}
@media(prefers-color-scheme:dark){:root{--bg:#11151c;--card:#1a202a;--ink:#e6e9ef;--soft:#98a2b3;
--line:#2b3340;--model:#8da2fb;--tool:#4fd1c5;--ask:#fbbf24;--bad:#f97066}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 system-ui,sans-serif}main{max-width:820px;margin:0 auto;padding:40px 20px}
h1{font-size:22px;margin:0 0 4px}.meta{color:var(--soft);margin:0 0 28px}
ol{list-style:none;margin:0;padding:0 0 0 22px;border-left:2px solid var(--line)}
li{position:relative;margin:0 0 14px;background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:12px 16px}
li:before{content:"";position:absolute;left:-30px;top:18px;width:12px;height:12px;border-radius:50%;
background:var(--c);border:3px solid var(--bg);box-sizing:content-box}
b{color:var(--c)}small{color:var(--soft);float:right}p{margin:4px 0 0;white-space:pre-wrap;
overflow-wrap:anywhere}code{font:13px/1.5 ui-monospace,monospace}
"""


def _rows(events: Sequence[Event]) -> list[tuple[str, str, str, str]]:
    """Color, title, note on the right, text."""
    rows = []
    names: dict[str, str] = {}
    for event in events:
        data = event.data
        match event.kind:
            case "started":
                rows.append(("model", "Task", data["model"], data["task"]))
            case "model":
                calls = []
                for call in data["calls"]:
                    names[call["id"]] = call["name"]
                    inside = ", ".join(f"{k}={json.dumps(v)}" for k, v in call["arguments"].items())
                    calls.append(f"{call['name']}({inside})")
                text = "\n".join(filter(None, [data["text"], *calls]))
                note = f"{data['milliseconds'] / 1000:.1f} s, {data['tokens']} tokens"
                rows.append(("model", "Model", note, text))
            case "asked":
                name = names.get(data["id"], "")
                rows.append(("ask", f"Question: may {name} run?", data["id"], data["reason"]))
            case "decided":
                title = "A person said yes" if data["approved"] else "A person said no"
                rows.append(("ask" if data["approved"] else "bad", title, data["id"], data["note"]))
            case "called":
                notes = [f"{data['milliseconds']} ms"]
                notes += ["text from outside"] if data["untrusted"] else []
                color = "tool" if data["ok"] else "bad"
                rows.append((color, data["name"], ", ".join(notes), data["content"]))
            case "finished":
                color = "tool" if data["status"] == "done" else "bad"
                rows.append((color, f"Finished: {data['status']}", "", ""))
    return rows


def actions(events: Sequence[Event]) -> list[str]:
    """The writes that really happened. The final text of a model can claim something else."""
    started = {event.data["id"] for event in events if event.kind == "calling"}
    good = {e.data["id"] for e in events if e.kind == "called" and e.data["ok"]} & started
    return [
        f"{call['name']} {json.dumps(call['arguments'])}"
        for event in events
        if event.kind == "model"
        for call in event.data["calls"]
        if call["id"] in good
    ]


def as_text(events: Sequence[Event]) -> str:
    lines = []
    for _, title, note, text in _rows(events):
        lines.append(f"{title}  ({note})" if note else title)
        lines += [f"    {line}" for line in text.splitlines()]
    return "\n".join(lines)


def as_html(run: str, events: Sequence[Event]) -> str:
    items = "".join(
        f'<li style="--c:var(--{color})"><small>{escape(note)}</small><b>{escape(title)}</b>'
        f"<p>{escape(text)}</p></li>"
        for color, title, note, text in _rows(events)
    )
    steps = sum(event.kind == "model" for event in events)
    tokens = sum(event.data["tokens"] for event in events if event.kind == "model")
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width"><title>Run {escape(run)}</title>'
        f"<style>{STYLE}</style><main><h1>Run {escape(run)}</h1>"
        f'<p class="meta">{steps} model calls, {tokens} tokens, {len(events)} events</p>'
        f"<ol>{items}</ol></main></html>"
    )
