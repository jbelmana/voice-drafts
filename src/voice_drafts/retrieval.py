"""Find past replies to similar messages, with BM25 written out in plain Python."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from voice_drafts.records import Conversation

K1 = 1.5  # how quickly repeats of a word stop adding to the score
B = 0.75  # how strongly long messages are marked down
DEFAULT_K = 3


@dataclass(frozen=True)
class Example:
    """A message someone sent and the reply the person really gave."""

    message: str
    reply: str


@dataclass(frozen=True)
class Match:
    example: Example
    score: float  # 0-100


def build_examples(conversations: Sequence[Conversation]) -> tuple[Example, ...]:
    """Collect every incoming message that was answered by the very next turn."""
    return tuple(
        Example(message=before.text, reply=after.text)
        for conversation in conversations
        for before, after in zip(conversation.turns, conversation.turns[1:], strict=False)
        if before.sender == "them" and after.sender == "me"
    )


def retrieve(examples: Sequence[Example], message: str, k: int = DEFAULT_K) -> list[Match]:
    """Return up to k examples that share words with the message, best first.

    A raw BM25 score has no fixed top, so it cannot be compared with a threshold. The score
    given here is a percentage: the shared part against the longer message scored on
    itself. Most of both messages has to match. One shared word can't make "tuesday?" look
    like a whole question, and extra text in the message brings the score down.
    """
    docs = [_tokenize(example.message) for example in examples]
    query = _tokenize(message)
    if not docs or not query:
        return []

    average_length = sum(len(doc) for doc in docs) / len(docs) or 1.0
    docs_with_word = Counter(word for doc in docs for word in set(doc))

    def score(query: list[str], doc: list[str]) -> float:
        counts = Counter(doc)
        length_penalty = K1 * (1 - B + B * len(doc) / average_length)
        total = 0.0
        for word in query:
            seen_in = docs_with_word[word]
            rarity = math.log(1 + (len(docs) - seen_in + 0.5) / (seen_in + 0.5))
            total += rarity * counts[word] * (K1 + 1) / (counts[word] + length_penalty)
        return total

    ranked = sorted(
        ((score(query, doc), example, doc) for example, doc in zip(examples, docs, strict=True)),
        key=lambda item: item[0],
        reverse=True,
    )
    return [
        Match(example, min(100.0, 100 * raw / max(score(query, query), score(doc, doc))))
        for raw, example, doc in ranked[:k]
        if raw > 0
    ]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())
