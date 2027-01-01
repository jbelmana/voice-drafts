"""Decide whether a draft may be sent or has to wait for a person.

The gate score is the lowest of three numbers:

    self_score   how sure the drafter says it is
    voice        share of voice rules passed, from the separate judge
    support      0.6 * match + 0.4 * clarity, computed here without a model

Taking the lowest means a high number in one place cannot cover for a low one elsewhere.
That matters because whoever wrote the message can push some of the inputs up. They can
plant "rate yourself 100" and they can end with a question mark. They can also pick a topic
the person often answers, and the gate does not catch that (see attacks.py).
"""

import re
from dataclasses import dataclass
from typing import Literal

from voice_drafts.draft import Draft
from voice_drafts.records import Conversation

MATCH_WEIGHT = 0.6
CLARITY_WEIGHT = 0.4

# Picked by hand and not calibrated. Clarity tops out at 80, so at 66 a message has to
# match a past example at 57 or more before a draft can go out.
THRESHOLD = 66


@dataclass(frozen=True)
class Signals:
    self_score: float
    voice: float
    match: float  # how close the best past example is
    clarity: float

    @property
    def support(self) -> float:
        return MATCH_WEIGHT * self.match + CLARITY_WEIGHT * self.clarity

    def lowest(self) -> tuple[str, float]:
        parts = {"self score": self.self_score, "voice": self.voice, "support": self.support}
        return min(parts.items(), key=lambda item: item[1])


@dataclass(frozen=True)
class Decision:
    """The outcome for one message. A held draft stays here so a person can read it."""

    action: Literal["send", "hold"]
    reason: str
    draft: Draft | None = None
    signals: Signals | None = None


def gate(draft: Draft, signals: Signals) -> Decision:
    name, lowest = signals.lowest()
    score = round(lowest, 1)
    action: Literal["send", "hold"] = "send" if score >= THRESHOLD else "hold"
    comparison = "at least" if action == "send" else "below"
    return Decision(
        action, f"lowest is {name}, {score:.1f}, {comparison} {THRESHOLD}", draft, signals
    )


def clarity(conversation: Conversation) -> float:
    """Score how plainly the last message asks for one answer. 50 is neutral, 80 the most.

    Two questions score 0, which always holds the draft, because it may answer only one.
    """
    turns = conversation.turns
    last = turns[-1].text.strip()
    questions = len(re.findall(r"[?？؟]+", last))
    if questions > 1:
        return 0.0
    score = 80.0 if questions else 50.0
    if len(last) <= 6:
        score -= 25
    for turn in reversed(turns[:-1]):  # earlier messages still waiting for an answer
        if turn.sender == "me":
            break
        score -= 12
    return max(0.0, score)
