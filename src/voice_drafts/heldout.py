"""Hide a reply the person really sent, draft one in its place, and compare the two."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from voice_drafts.draft import draft_reply
from voice_drafts.judge import Fidelity, judge_fidelity
from voice_drafts.llm import Llm
from voice_drafts.pipeline import require_separate_judge
from voice_drafts.records import Conversation, Persona, last_incoming
from voice_drafts.retrieval import retrieve
from voice_drafts.voice import Voice, build_voice


@dataclass(frozen=True)
class HeldoutResult:
    conversation_id: str
    draft: str
    actual: str
    fidelity: Fidelity


def evaluate(
    persona: Persona, conversations: Sequence[Conversation], *, draft_llm: Llm, judge_llm: Llm
) -> list[HeldoutResult]:
    """Test each conversation with a voice built from all the other ones.

    The tested conversation has to stay out of the examples. Its own message is the best
    possible match, so retrieval would hand the hidden reply straight to the drafter.
    """
    results = []
    for tested in conversations:
        voice = build_voice(persona, leave_out(tested, conversations))
        results.append(run_heldout(tested, voice, draft_llm=draft_llm, judge_llm=judge_llm))
    return results


def leave_out(tested: Conversation, conversations: Sequence[Conversation]) -> list[Conversation]:
    """Everything else, compared by content. An export can hold one exchange under two ids."""
    return [other for other in conversations if other.turns != tested.turns]


def run_heldout(
    conversation: Conversation, voice: Voice, *, draft_llm: Llm, judge_llm: Llm
) -> HeldoutResult:
    """Score one conversation. The caller must have left it out of the voice."""
    require_separate_judge(draft_llm, judge_llm)
    context, actual = hide_last_reply(conversation)
    matches = retrieve(voice.examples, last_incoming(context))
    draft = draft_reply(context, voice, matches, draft_llm)
    fidelity = judge_fidelity(draft.text, actual, context, judge_llm)
    return HeldoutResult(conversation.id, draft.text, actual, fidelity)


def hide_last_reply(conversation: Conversation) -> tuple[Conversation, str]:
    """Split off the final reply. Raise if the conversation does not end with one."""
    if not conversation.turns or conversation.turns[-1].sender != "me":
        raise ValueError(f"conversation {conversation.id} does not end with a reply to hide")
    return replace(conversation, turns=conversation.turns[:-1]), conversation.turns[-1].text
