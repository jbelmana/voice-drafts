"""Load the invented example data that ships with the package."""

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from voice_drafts.records import Conversation, Persona, Turn


@dataclass(frozen=True)
class Dataset:
    persona: Persona
    history: list[Conversation]  # past conversations, each ending with a real reply
    inbox: list[Conversation]  # new messages for the demo


def load_dataset() -> Dataset:
    text = files("voice_drafts").joinpath("data/invented.json").read_text(encoding="utf-8")
    data = json.loads(text)
    persona = Persona(name=data["persona"]["name"], rules=tuple(data["persona"]["rules"]))
    return Dataset(persona, _conversations(data["history"]), _conversations(data["inbox"]))


def _conversations(items: dict[str, Any]) -> list[Conversation]:
    return [
        Conversation(id=key, turns=tuple(Turn(sender, text) for sender, text in turns))
        for key, turns in items.items()
    ]
