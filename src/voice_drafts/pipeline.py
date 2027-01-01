"""One incoming message, from triage to a decision."""

from voice_drafts.draft import draft_reply
from voice_drafts.gate import Decision, Signals, clarity, gate
from voice_drafts.judge import judge_voice
from voice_drafts.llm import Llm
from voice_drafts.records import Conversation, last_incoming
from voice_drafts.retrieval import retrieve
from voice_drafts.triage import DRAFT_THRESHOLD, score_need
from voice_drafts.voice import Voice


def decide(
    conversation: Conversation, voice: Voice, *, triage_llm: Llm, draft_llm: Llm, judge_llm: Llm
) -> Decision:
    """Draft a reply and say whether it may be sent. Nothing in this repo sends anything."""
    require_separate_judge(draft_llm, judge_llm)
    message = last_incoming(conversation)

    triage = score_need(conversation, triage_llm)
    if triage.score < DRAFT_THRESHOLD:
        return Decision("hold", f"not drafted, need for a reply is {triage.score}")

    matches = retrieve(voice.examples, message)
    draft = draft_reply(conversation, voice, matches, draft_llm)
    signals = Signals(
        self_score=draft.self_score,
        voice=judge_voice(draft.text, voice.persona.rules, judge_llm),
        match=matches[0].score if matches else 0.0,
        clarity=clarity(conversation),
    )
    return gate(draft, signals)


def require_separate_judge(draft_llm: Llm, judge_llm: Llm) -> None:
    """Catch the easy mistake of passing one model as both drafter and judge.

    Two wrappers around the same model would still get through.
    """
    if draft_llm is judge_llm:
        raise ValueError("the drafter and the judge must be different models")
