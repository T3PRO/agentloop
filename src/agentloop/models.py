"""Language models behind one interface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .tools import Tool

# {"role": "user", "text"}, {"role": "assistant", "text", "calls", "raw"} or {"role": "tool", ...}
Message = dict[str, Any]


class ModelError(RuntimeError):
    """The model did not answer. The run can be resumed later."""


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Reply:
    text: str = ""
    calls: tuple[Call, ...] = ()
    tokens: int = 0
    refused: bool = False
    # The provider's own form of the reply, for providers that want it back unchanged.
    raw: list[dict[str, Any]] = field(default_factory=list)


class Model(Protocol):
    name: str

    def reply(self, system: str, messages: list[Message], tools: Sequence[Tool]) -> Reply: ...


class Scripted:
    """Gives prepared replies in order. For demos and tests."""

    name = "script"

    def __init__(self, replies: Sequence[Reply]) -> None:
        self.replies = replies

    def reply(self, system: str, messages: list[Message], tools: Sequence[Tool]) -> Reply:
        turn = sum(message["role"] == "assistant" for message in messages)
        if turn >= len(self.replies):
            raise ModelError("the script has no more replies")
        return self.replies[turn]


class Ollama:
    def __init__(
        self,
        model: str,
        url: str = "http://127.0.0.1:11434",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = f"ollama:{model}"
        self._model = model
        self._http = httpx.Client(base_url=url, timeout=300, transport=transport)

    def reply(self, system: str, messages: list[Message], tools: Sequence[Tool]) -> Reply:
        sent: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for message in messages:
            if message["role"] == "user":
                sent.append({"role": "user", "content": message["text"]})
            elif message["role"] == "assistant":
                calls = [
                    {"function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in message["calls"]
                ]
                sent.append({"role": "assistant", "content": message["text"], "tool_calls": calls})
            else:
                sent += [
                    {"role": "tool", "tool_name": r["name"], "content": r["content"]}
                    for r in message["results"]
                ]
        functions = [
            {"name": t.name, "description": t.description, "parameters": t.schema} for t in tools
        ]
        body = {
            "model": self._model,
            "messages": sent,
            "tools": [{"type": "function", "function": f} for f in functions],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
        try:
            response = self._http.post("/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
            found = data["message"]
            turn = sum(message["role"] == "assistant" for message in messages)
            calls_made = tuple(
                Call(f"c{turn}_{i}", c["function"]["name"], dict(c["function"]["arguments"]))
                for i, c in enumerate(found.get("tool_calls") or ())
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise ModelError(f"ollama: {type(error).__name__}: {error}") from error
        tokens = data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
        return Reply(found.get("content", "").strip(), calls_made, tokens)


class Claude:
    def __init__(self, model: str = "claude-opus-5-6", client: Any = None) -> None:
        import anthropic

        self.name = f"claude:{model}"
        self._model = model
        self._sdk = anthropic
        self._client: anthropic.Anthropic = client or anthropic.Anthropic()

    def reply(self, system: str, messages: list[Message], tools: Sequence[Tool]) -> Reply:
        from anthropic.types.beta import BetaMessageParam, BetaToolParam

        sent: list[BetaMessageParam] = []
        for message in messages:
            if message["role"] == "user":
                sent.append({"role": "user", "content": message["text"]})
            elif message["role"] == "assistant":
                # The blocks go back unchanged: they also hold the model's own thinking.
                sent.append({"role": "assistant", "content": message["raw"]})
            else:
                sent.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": r["id"],
                                "content": r["content"],
                                "is_error": not r["ok"],
                            }
                            for r in message["results"]
                        ],
                    }
                )
        offered: list[BetaToolParam] = [
            {"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools
        ]
        try:
            answer = self._client.beta.messages.create(
                model=self._model,
                max_tokens=16000,
                system=system,
                messages=sent,
                tools=offered,
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except self._sdk.APIError as error:
            raise ModelError(f"claude: {type(error).__name__}") from error
        tokens = answer.usage.input_tokens + answer.usage.output_tokens
        if answer.stop_reason == "refusal":
            return Reply(tokens=tokens, refused=True)
        if answer.stop_reason not in ("end_turn", "tool_use"):
            raise ModelError(f"claude stopped early: {answer.stop_reason}")
        return Reply(
            text="".join(b.text for b in answer.content if b.type == "text"),
            calls=tuple(
                Call(b.id, b.name, dict(b.input)) for b in answer.content if b.type == "tool_use"
            ),
            tokens=tokens,
            raw=[b.model_dump(mode="json", exclude_none=True) for b in answer.content],
        )


def make_model(spec: str) -> Model:
    provider, _, model = spec.partition(":")
    if provider == "ollama" and model:
        return Ollama(model)
    if provider == "claude":
        return Claude(model or "claude-opus-5-6")
    raise ValueError(f"unknown model {spec!r}: use ollama:NAME or claude[:NAME]")
