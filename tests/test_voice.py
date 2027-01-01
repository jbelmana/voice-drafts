import pytest
from helpers import conversation

from voice_drafts.voice import MAX_SAMPLE_LINES, build_voice, describe_style


def test_style_counts():
    style = describe_style(["yeah", "Sure thing", "ok 😅", "no"])
    assert style.median_length == 4
    assert style.p90_length == 10
    assert style.emoji_share == 0.25
    assert style.lowercase_start_share == 0.75


def test_sample_lines_are_limited_and_unique():
    style = describe_style(["k", "x" * 200, "same", "same", *(f"line {n}" for n in range(20))])
    assert len(style.sample_lines) == MAX_SAMPLE_LINES
    assert style.sample_lines[:2] == ("same", "line 0")


def test_voice_learns_only_from_the_persons_own_lines(dataset):
    talk = conversation(("them", "INCOMING"), ("me", "my reply"))
    assert build_voice(dataset.persona, [talk]).style.sample_lines == ("my reply",)


def test_no_past_replies_is_an_error(dataset):
    with pytest.raises(ValueError, match="no past replies"):
        build_voice(dataset.persona, [])
