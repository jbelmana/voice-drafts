"""Find past replies to similar messages, with BM25 written out in plain Python."""

import math
import re
import unicodedata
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

    BM25 picks the order. Its score has no fixed top, so it can't be compared with a
    threshold. The score given here is the words both messages have as a share of all the words
    in either, where a rare word counts for more. Each word counts once. Saying a familiar
    question three times gains nothing, and every new word costs something.
    """
    docs = [_tokenize(example.message) for example in examples]
    query = set(_tokenize(message))
    if not docs or not query:
        return []

    average_length = sum(len(doc) for doc in docs) / len(docs) or 1.0
    docs_with_word = Counter(word for doc in docs for word in set(doc))

    def rarity(word: str) -> float:
        seen_in = docs_with_word[word]
        return math.log(1 + (len(docs) - seen_in + 0.5) / (seen_in + 0.5))

    def weight(words: set[str]) -> float:
        return math.fsum(map(rarity, words))

    def bm25(doc: list[str]) -> float:
        counts = Counter(doc)
        length_penalty = K1 * (1 - B + B * len(doc) / average_length)
        return math.fsum(
            rarity(word) * counts[word] * (K1 + 1) / (counts[word] + length_penalty)
            for word in query
        )

    def overlap(doc: list[str]) -> float:
        words = set(doc)
        return 100 * weight(query & words) / weight(query | words)

    pairs = [pair for pair in zip(examples, docs, strict=True) if query & set(pair[1])]
    pairs.sort(key=lambda pair: bm25(pair[1]), reverse=True)
    return [Match(example, overlap(doc)) for example, doc in pairs[:k]]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).lower())  # reads ⓐ as a
