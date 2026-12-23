"""Turn a typed Python function into a tool that a model can call."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

KEY = "idempotency_key"


class BadCall(ValueError):
    """The model asked for something that does not fit the tool. It gets the text as an answer."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    function: Callable[..., Any]
    arguments: type[BaseModel]
    effect: Literal["read", "write"]
    approval: Callable[[dict[str, Any]], bool]
    untrusted: bool
    takes_key: bool

    @property
    def schema(self) -> dict[str, Any]:
        return self.arguments.model_json_schema()

    def check(self, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            parsed = self.arguments.model_validate(arguments)
        except ValidationError as error:
            problems = [
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in error.errors()
            ]
            raise BadCall("; ".join(problems)) from error
        return {name: getattr(parsed, name) for name in self.arguments.model_fields}

    def run(self, arguments: dict[str, Any], key: str) -> str:
        values = self.check(arguments)
        if self.takes_key:
            values[KEY] = key
        result = self.function(**values)
        return result if isinstance(result, str) else json.dumps(result, default=str)


def tool(
    *,
    effect: Literal["read", "write"] = "write",
    approval: bool | Callable[[dict[str, Any]], bool] = False,
    untrusted: bool = False,
) -> Callable[[Callable[..., Any]], Tool]:
    """Describe a function to the runtime.

    effect     "read" may be repeated and run in parallel. "write", the default, may not.
    approval   True, or a function of the arguments: a person has to agree first.
    untrusted  The result contains text from strangers, such as an email or a web page.

    A function with a parameter `idempotency_key` gets a key that stays the same when the call is
    repeated after a crash. The model does not see this parameter.
    """

    def wrap(function: Callable[..., Any]) -> Tool:
        hints = get_type_hints(function, include_extras=True)
        parameters = inspect.signature(function).parameters
        name = getattr(function, "__name__", "tool")
        fields: dict[str, Any] = {}
        for parameter in parameters.values():
            if parameter.name == KEY:
                continue
            if parameter.name not in hints:
                raise TypeError(f"{name}: parameter {parameter.name!r} needs a type")
            default = ... if parameter.default is parameter.empty else parameter.default
            fields[parameter.name] = (hints[parameter.name], default)
        description = inspect.getdoc(function)
        if not description:
            raise TypeError(f"{name}: a docstring is needed, the model reads it")
        return Tool(
            name=name,
            description=description,
            function=function,
            arguments=create_model(name, __config__=ConfigDict(extra="forbid"), **fields),
            effect=effect,
            approval=approval if callable(approval) else (lambda _: approval),
            untrusted=untrusted,
            takes_key=KEY in parameters,
        )

    return wrap
