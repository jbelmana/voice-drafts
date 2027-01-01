"""Ask a cheap model whether a message needs a reply, before paying for a draft."""

from dataclasses import dataclass
from typing import Any

from voice_drafts.llm import Llm, ask_json, read_score, read_text
from voice_drafts.prompting import DATA_RULE, fence_turns
from voice_drafts.records import Conversation

DRAFT_THRESHOLD = 30
CONTEXT_TURNS = 6


@dataclass(frozen=True)
class Triage:
    score: int
    reason: str


def score_need(conversation: Conversation, llm: Llm) -> Triage:
    """Score from 0 (nothing to answer) to 100 (someone is waiting for an answer)."""
    return ask_json(llm, build_triage_prompt(conversation), _parse)


def build_triage_prompt(conversation: Conversation) -> str:
    return "\n\n".join(
        [
            "Score how much the last message in the conversation needs a reply, from 0 "
            "(nothing to answer) to 100 (someone is waiting for an answer).",
            DATA_RULE,
            fence_turns(conversation.turns[-CONTEXT_TURNS:]),
            'Answer with only this JSON object: {"score": <0-100>, "reason": "<one short line>"}',
        ]
    )


def _parse(data: dict[str, Any]) -> Triage:
    return Triage(score=read_score(data, "score"), reason=read_text(data, "reason"))
