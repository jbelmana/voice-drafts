"""The model interface, and one helper for getting validated JSON out of a model.

A model here is any function that takes a list of chat messages and returns text.
Most of this repo runs on the fakes in fakes.py. claude_cli.py is a real one.
"""

import json
from collections.abc import Callable
from typing import Any

Messages = list[dict[str, str]]
Llm = Callable[[Messages], str]


def ask_json[T](llm: Llm, prompt: str, parse: Callable[[dict[str, Any]], T]) -> T:
    """Ask, parse, and retry once if the answer is invalid. A second failure raises.

    There is no default value on failure. A made-up score would look like a real one
    to the gate.
    """
    messages = [{"role": "user", "content": prompt}]
    raw = llm(messages)
    try:
        return parse(load_object(raw))
    except ValueError as error:
        # The bad answer stays out of the retry. It may quote planted text, outside any block.
        note = f"Your last answer was invalid: {error}. Send only the JSON object."
        retry = [*messages, {"role": "user", "content": note}]
        return parse(load_object(llm(retry)))


def load_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object, allowing for the Markdown code fence models often add.

    Errors give the length of the answer and never its text, because the text can
    quote a private conversation and errors end up in logs.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.partition("\n")[2].rpartition("```")[0] or text.partition("\n")[2]
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError(f"answer is not valid JSON ({len(raw)} characters)") from None
    if not isinstance(value, dict):
        raise ValueError(f"answer is a JSON {type(value).__name__}, expected an object")
    return value


def read_score(data: dict[str, Any], key: str) -> int:
    """Read a whole number from 0 to 100. True and False are ints in Python, so refuse them."""
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 100:
        raise ValueError(f"{key} must be a whole number from 0 to 100")
    return value


def read_text(data: dict[str, Any], key: str) -> str:
    """Read a string that is not blank."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be text and not blank")
    return value.strip()
