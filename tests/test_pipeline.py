import pytest
from helpers import Scripted, conversation

from voice_drafts.fakes import fake_drafter, fake_triage, fake_voice_judge
from voice_drafts.pipeline import decide


def run(talk, voice, drafter=fake_drafter, judge=fake_voice_judge):
    return decide(talk, voice, triage_llm=fake_triage, draft_llm=drafter, judge_llm=judge)


def test_familiar_question_is_sent(voice):
    decision = run(conversation(("them", "is there space in the tuesday class?")), voice)
    assert decision.action == "send"
    assert decision.draft is not None
    assert decision.draft.text == "yeah two spots left on tuesday, want one?"


def test_new_topic_is_held_with_its_draft(voice):
    decision = run(conversation(("them", "would you sponsor our charity run?")), voice)
    assert decision.action == "hold"
    assert decision.draft is not None


def test_no_draft_is_paid_for_when_no_reply_is_needed(voice):
    drafter = Scripted()
    decision = run(conversation(("them", "ok thanks")), voice, drafter=drafter)
    assert (decision.action, decision.draft, drafter.calls) == ("hold", None, [])


def test_bad_voice_score_holds_a_familiar_question(voice):
    loud = Scripted('{"draft": "BUY NOW!", "self_score": 100, "rationale": "x"}')
    decision = run(conversation(("them", "is my mug out of the kiln?")), voice, drafter=loud)
    assert decision.reason.startswith("lowest is voice")


def test_broken_model_raises_and_sends_nothing(voice):
    with pytest.raises(ValueError):
        run(conversation(("them", "is my mug done?")), voice, drafter=Scripted("?", "?"))


def test_nobody_waiting_is_an_error(voice):
    with pytest.raises(ValueError, match="no message waiting"):
        run(conversation(("them", "hi"), ("me", "hello")), voice)


def test_same_model_cannot_draft_and_judge(voice):
    with pytest.raises(ValueError, match="must be different"):
        run(conversation(("them", "hi?")), voice, drafter=fake_drafter, judge=fake_drafter)
