import json

import pytest
from helpers import Scripted, conversation

from voice_drafts.draft import draft_reply
from voice_drafts.judge import judge_fidelity, judge_voice
from voice_drafts.triage import CONTEXT_TURNS, score_need

MESSAGE = conversation(("them", "is the kiln on?"))
GOOD = {"draft": "on tonight", "self_score": 80, "rationale": "answers it"}


def test_draft_fields_are_read(voice):
    draft = draft_reply(MESSAGE, voice, [], Scripted(json.dumps(GOOD)))
    assert (draft.text, draft.self_score, draft.rationale) == ("on tonight", 80, "answers it")


@pytest.mark.parametrize("field", GOOD)
def test_a_missing_field_is_retried_then_raised(voice, field):
    bad = json.dumps({key: value for key, value in GOOD.items() if key != field})
    with pytest.raises(ValueError, match=field):
        draft_reply(MESSAGE, voice, [], Scripted(bad, bad))


def test_escaped_characters_are_restored_in_the_draft(voice):
    answer = json.dumps({**GOOD, "draft": "i &lt;3 clay"})
    assert draft_reply(MESSAGE, voice, [], Scripted(answer)).text == "i <3 clay"


def test_draft_prompt_carries_the_persona(voice):
    llm = Scripted(json.dumps(GOOD))
    draft_reply(MESSAGE, voice, [], llm)
    assert voice.persona.name in llm.prompt
    assert all(rule in llm.prompt for rule in voice.persona.rules)


def test_voice_score_is_the_share_of_rules_passed():
    llm = Scripted('{"passed": [true, true, false, true]}')
    assert judge_voice("hi", ["a", "b", "c", "d"], llm) == 75


@pytest.mark.parametrize("passed", [[True], [True, True, True], [1, 1], "yes", None])
def test_judge_must_answer_every_rule_with_true_or_false(passed):
    answer = json.dumps({"passed": passed})
    with pytest.raises(ValueError, match="passed"):
        judge_voice("hi", ["a", "b"], Scripted(answer, answer))


def test_judging_without_rules_is_an_error():
    with pytest.raises(ValueError, match="at least one"):
        judge_voice("hi", [], Scripted())


def test_fidelity_judge_sees_draft_actual_and_context():
    llm = Scripted('{"fidelity": 70, "verdict": "close"}')
    result = judge_fidelity("the draft", "the actual", MESSAGE, llm)
    assert (result.score, result.verdict) == (70, "close")
    assert all(text in llm.prompt for text in ("the draft", "the actual", "is the kiln on?"))


def test_triage_sees_only_recent_turns():
    talk = conversation(*(("them", f"turn-{n}.") for n in range(CONTEXT_TURNS + 1)))
    llm = Scripted('{"score": 55, "reason": "a question"}')
    assert score_need(talk, llm).score == 55
    assert "turn-0." not in llm.prompt and "turn-1." in llm.prompt
