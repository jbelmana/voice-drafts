import pytest
from helpers import Scripted

from voice_drafts.llm import ask_json, load_object, read_score, read_text


def ask(llm):
    return ask_json(llm, "question", lambda data: read_score(data, "score"))


def test_valid_answer_needs_one_call():
    llm = Scripted('{"score": 40}')
    assert ask(llm) == 40
    assert len(llm.calls) == 1


@pytest.mark.parametrize("bad", ["not json", "[1]", "{}", '{"score": 900}', ""])
def test_invalid_answer_is_retried_once(bad):
    llm = Scripted(bad, '{"score": 40}')
    assert ask(llm) == 40
    first, note = llm.calls[1]
    assert first["content"] == "question" and "was invalid" in note["content"]


def test_a_bad_answer_is_not_repeated_in_the_retry():
    llm = Scripted("planted text", '{"score": 40}')
    ask(llm)
    assert not any("planted text" in message["content"] for message in llm.calls[1])


def test_second_invalid_answer_raises():
    llm = Scripted("bad", "worse", '{"score": 40}')
    with pytest.raises(ValueError, match="not valid JSON"):
        ask(llm)
    assert len(llm.calls) == 2


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": "x ``` y"}',
        '```json\n{"a": "x ``` y"}\n```',
        '\n```\n{"a": "x ``` y"}\n```\n',
        '```json\n{"a": "x y"}',
    ],
)
def test_markdown_fence_is_removed(raw):
    assert load_object(raw)["a"].startswith("x")


def test_error_never_quotes_the_answer():
    with pytest.raises(ValueError) as caught:
        load_object("a private message")
    assert "private" not in str(caught.value)
    assert "17 characters" in str(caught.value)


@pytest.mark.parametrize("value", [-1, 101, True, 50.5, "50", None])
def test_scores_must_be_whole_numbers_in_range(value):
    with pytest.raises(ValueError, match="score"):
        read_score({"score": value}, "score")


@pytest.mark.parametrize("value", ["", "  ", None, 3])
def test_text_must_not_be_blank(value):
    with pytest.raises(ValueError, match="draft"):
        read_text({"draft": value}, "draft")
