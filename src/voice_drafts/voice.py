"""Describe how a person writes, using counts from their past replies."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from voice_drafts.records import Conversation, Persona
from voice_drafts.retrieval import Example, build_examples

MAX_SAMPLE_LINES = 8
SAMPLE_LENGTH = range(3, 121)  # skip "k" and skip essays

# Covers the common emoji blocks. It is enough to spot a habit.
_EMOJI = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf]")


@dataclass(frozen=True)
class Style:
    median_length: int
    p90_length: int
    emoji_share: float
    lowercase_start_share: float
    sample_lines: tuple[str, ...]


@dataclass(frozen=True)
class Voice:
    """Everything the drafter knows about the person."""

    persona: Persona
    style: Style
    examples: tuple[Example, ...]


def build_voice(persona: Persona, conversations: Sequence[Conversation]) -> Voice:
    replies = [
        turn.text
        for conversation in conversations
        for turn in conversation.turns
        if turn.sender == "me" and turn.text.strip()
    ]
    return Voice(persona, describe_style(replies), build_examples(conversations))


def describe_style(replies: Sequence[str]) -> Style:
    if not replies:
        raise ValueError("no past replies to learn a voice from")
    lengths = sorted(len(reply) for reply in replies)
    samples = [reply for reply in dict.fromkeys(replies) if len(reply) in SAMPLE_LENGTH]
    return Style(
        median_length=round(median(lengths)),
        p90_length=lengths[round(0.9 * (len(lengths) - 1))],
        emoji_share=sum(bool(_EMOJI.search(reply)) for reply in replies) / len(replies),
        lowercase_start_share=sum(reply[0].islower() for reply in replies) / len(replies),
        sample_lines=tuple(samples[:MAX_SAMPLE_LINES]),
    )
