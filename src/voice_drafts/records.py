"""The plain data types shared by every module."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Turn:
    """One message. "me" is the person whose voice is being copied."""

    sender: Literal["them", "me"]
    text: str


@dataclass(frozen=True)
class Conversation:
    id: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Persona:
    """Who the drafts should sound like, and the rules a draft is judged on."""

    name: str
    rules: tuple[str, ...]


def last_incoming(conversation: Conversation) -> str:
    """Return the message waiting for an answer. Raise if nobody is waiting."""
    if not conversation.turns or conversation.turns[-1].sender != "them":
        raise ValueError(f"conversation {conversation.id} has no message waiting for a reply")
    return conversation.turns[-1].text
