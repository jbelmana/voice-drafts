"""Two judges. One checks a draft against the voice rules, for the gate. The other
compares a draft with the real reply, for the held-out evaluation.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from voice_drafts.llm import Llm, ask_json, read_score, read_text
from voice_drafts.prompting import DATA_RULE, fence
from voice_drafts.records import Conversation


@dataclass(frozen=True)
class Fidelity:
    score: int  # 0-100
    verdict: str


def judge_voice(draft: str, rules: Sequence[str], llm: Llm) -> int:
    """Return the percentage of voice rules the draft passes.

    The judge answers pass or fail for each rule and the code does the arithmetic. A
    judge that skips a rule is an error, so a short answer cannot count as a clean one.
    """
    if not rules:
        raise ValueError("a persona needs at least one voice rule")

    def parse(data: dict[str, Any]) -> int:
        passed = data.get("passed")
        if not isinstance(passed, list) or len(passed) != len(rules):
            raise ValueError(f"passed must be a list of {len(rules)} answers")
        if not all(isinstance(answer, bool) for answer in passed):
            raise ValueError("every answer in passed must be true or false")
        return round(100 * sum(passed) / len(rules))

    return ask_json(llm, build_voice_prompt(draft, rules), parse)


def build_voice_prompt(draft: str, rules: Sequence[str]) -> str:
    return "\n\n".join(
        [
            "Check the draft against each voice rule.",
            "\n".join(f"{number}. {rule}" for number, rule in enumerate(rules, start=1)),
            DATA_RULE,
            fence("draft", draft),
            'Answer with only this JSON object, one true or false per rule in order: {"passed": '
            "[<true if the draft follows rule 1>, ...]}",
        ]
    )


def judge_fidelity(draft: str, actual: str, context: Conversation, llm: Llm) -> Fidelity:
    """Score how close a draft comes to the reply the person really sent."""

    def parse(data: dict[str, Any]) -> Fidelity:
        return Fidelity(score=read_score(data, "fidelity"), verdict=read_text(data, "verdict"))

    return ask_json(llm, build_fidelity_prompt(draft, actual, context), parse)


def build_fidelity_prompt(draft: str, actual: str, context: Conversation) -> str:
    comparison = {
        "conversation": [{"from": turn.sender, "text": turn.text} for turn in context.turns],
        "actual_reply": actual,
        "draft": draft,
    }
    return "\n\n".join(
        [
            "Score from 0 to 100 how well the draft matches the actual reply in voice, length "
            "and intent, given the conversation before it.",
            DATA_RULE,
            fence("comparison", comparison),
            'Answer with only this JSON object: {"fidelity": <0-100>, "verdict": "<a few words>"}',
        ]
    )
