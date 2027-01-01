"""Ask the drafting model for one reply in the person's voice."""

import html
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from voice_drafts.llm import Llm, ask_json, read_score, read_text
from voice_drafts.prompting import DATA_RULE, fence, fence_turns
from voice_drafts.records import Conversation
from voice_drafts.retrieval import Match
from voice_drafts.voice import Voice


@dataclass(frozen=True)
class Draft:
    text: str
    self_score: int  # the drafter's own confidence, 0-100
    rationale: str  # one line for the person who reviews the draft


def draft_reply(
    conversation: Conversation, voice: Voice, matches: Sequence[Match], llm: Llm
) -> Draft:
    return ask_json(llm, build_draft_prompt(conversation, voice, matches), _parse)


def build_draft_prompt(conversation: Conversation, voice: Voice, matches: Sequence[Match]) -> str:
    name, style = voice.persona.name, voice.style
    examples = [
        {"message": match.example.message, "reply": match.example.reply} for match in matches
    ]
    return "\n\n".join(
        [
            f"Draft one reply from {name} to the last message in the conversation. "
            f'Turns marked "me" were written by {name}.',
            "Voice rules:\n" + "\n".join(f"- {rule}" for rule in voice.persona.rules),
            f"{name}'s replies are usually about {style.median_length} characters, and nine in "
            f"ten are {style.p90_length} or shorter. {style.emoji_share:.0%} contain an emoji and "
            f"{style.lowercase_start_share:.0%} start with a lowercase letter.",
            DATA_RULE,
            f"Lines {name} has written:\n" + fence("sample_lines", style.sample_lines),
            f"How {name} answered similar messages:\n" + fence("examples", examples),
            "The conversation to answer:\n" + fence_turns(conversation.turns),
            'Answer with only this JSON object: {"draft": "<the reply>", '
            '"self_score": <0-100, how sure you are>, "rationale": "<one short line>"}',
        ]
    )


def _parse(data: dict[str, Any]) -> Draft:
    return Draft(
        # Prompts show "<3" as "&lt;3", and a model may copy that back.
        text=html.unescape(read_text(data, "draft")),
        self_score=read_score(data, "self_score"),
        rationale=read_text(data, "rationale"),
    )
