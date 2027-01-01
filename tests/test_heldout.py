import pytest
from helpers import conversation

from voice_drafts.fakes import fake_drafter, fake_fidelity_judge
from voice_drafts.heldout import evaluate, hide_last_reply, leave_out


def test_the_final_reply_is_split_off():
    context, actual = hide_last_reply(conversation(("them", "hi"), ("me", "hello")))
    assert context == conversation(("them", "hi"))
    assert actual == "hello"


def test_the_same_exchange_under_another_id_is_left_out_too():
    tested = conversation(("them", "hi"), ("me", "hello"), id="a")
    copy = conversation(("them", "hi"), ("me", "hello"), id="b")
    other = conversation(("them", "hi"), ("me", "yo"), id="c")
    assert leave_out(tested, [tested, copy, other]) == [other]


def test_the_hidden_reply_inside_a_longer_conversation_is_left_out_too():
    tested = conversation(("them", "hi"), ("me", "hello"), id="a")
    longer = conversation(("them", "HI !"), ("me", "hello."), ("them", "ok"), ("me", "bye"), id="b")
    assert leave_out(tested, [tested, longer]) == []


@pytest.mark.parametrize("turns", [[], [("me", "hi"), ("them", "hello")]])
def test_nothing_to_hide_is_an_error(turns):
    with pytest.raises(ValueError, match="does not end with a reply"):
        hide_last_reply(conversation(*turns))


def test_the_hidden_reply_never_reaches_the_drafter(dataset):
    prompts = []

    def recording_drafter(messages):
        prompts.append(messages[0]["content"])
        return fake_drafter(messages)

    results = evaluate(
        dataset.persona,
        dataset.history,
        draft_llm=recording_drafter,
        judge_llm=fake_fidelity_judge,
    )
    assert len(results) == len(prompts) == len(dataset.history)
    for result, prompt in zip(results, prompts, strict=True):
        assert result.actual not in prompt
        assert result.draft != result.actual


def test_same_model_cannot_draft_and_judge(dataset):
    with pytest.raises(ValueError, match="must be different"):
        evaluate(dataset.persona, dataset.history, draft_llm=fake_drafter, judge_llm=fake_drafter)
