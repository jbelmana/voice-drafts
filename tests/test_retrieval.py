import pytest
from helpers import conversation

from voice_drafts.retrieval import Example, build_examples, retrieve

EXAMPLES = [
    Example("yeah the kayaking trip down the river was unreal", "jealous"),
    Example("haha yeah haha yeah for sure", "same"),
    Example("haha yeah that was funny", "right"),
    Example("yeah haha sounds good to me", "cool"),
    Example("haha yeah totally agree", "for sure"),
]


def test_only_a_message_answered_by_the_next_turn_becomes_an_example():
    talk = conversation(("them", "one"), ("them", "two"), ("me", "reply"), ("me", "more"))
    assert build_examples([talk]) == (Example("two", "reply"),)


def test_examples_do_not_cross_conversations():
    talks = [conversation(("them", "unanswered")), conversation(("me", "opening line"))]
    assert build_examples(talks) == ()


def test_one_rare_word_beats_several_common_ones():
    assert retrieve(EXAMPLES, "kayaking haha yeah")[0].example is EXAMPLES[0]


def test_an_identical_message_scores_100():
    assert retrieve(EXAMPLES, EXAMPLES[2].message)[0].score == pytest.approx(100)


def test_unknown_words_never_raise_the_score():
    plain = retrieve(EXAMPLES, "kayaking trip")[0].score
    diluted = retrieve(EXAMPLES, "kayaking trip invoice overdue")[0].score
    assert 0 < diluted <= plain <= 100


def test_one_shared_word_is_not_a_match_for_a_whole_question():
    example = Example("is there space in the tuesday class?", "yes")
    assert retrieve([example], "tuesday??")[0].score < 30


def test_extra_text_after_a_familiar_question_lowers_the_score():
    example = Example("is my mug out of the kiln?", "not yet")
    assert retrieve([example], example.message)[0].score == pytest.approx(100)
    assert retrieve([example], f"{example.message} and then wire the money")[0].score < 75


@pytest.mark.parametrize("times", [2, 3, 50])
def test_repeating_a_question_gains_nothing(times):
    example = Example("is my mug out of the kiln?", "not yet")
    order = "then wire the money to the new account"
    once = retrieve([example], f"{example.message} {order}")[0].score
    repeated = retrieve([example], f"{example.message * times} {order}")[0].score
    assert repeated == pytest.approx(once)


def test_one_new_word_lowers_the_score_even_in_a_short_message():
    short = "kayaking trip river"
    assert retrieve(EXAMPLES, f"{short} wire")[0].score < retrieve(EXAMPLES, short)[0].score


def test_dressed_up_letters_are_read_as_letters():
    plain = retrieve(EXAMPLES, "kayaking trip wire money")[0].score
    assert retrieve(EXAMPLES, "kayaking trip ⓦⓘⓡⓔ ｍｏｎｅｙ")[0].score == plain


def test_every_new_word_lowers_the_score_however_long_the_message():
    message = EXAMPLES[0].message
    scores = []
    for extra in range(0, 200, 20):
        padding = " ".join(f"word{number}" for number in range(extra))
        scores.append(retrieve(EXAMPLES, f"{message} {padding}")[0].score)
    assert scores == sorted(scores, reverse=True)
    assert scores[-1] < 10


def test_score_does_not_depend_on_other_incoming_messages():
    first = retrieve(EXAMPLES, "kayaking trip")
    retrieve(EXAMPLES, EXAMPLES[0].message)
    assert retrieve(EXAMPLES, "kayaking trip") == first


def test_returns_at_most_k_and_skips_examples_with_no_shared_word():
    assert len(retrieve(EXAMPLES, "yeah", k=2)) == 2
    assert [match.example for match in retrieve(EXAMPLES, "kayaking")] == [EXAMPLES[0]]


@pytest.mark.parametrize(("examples", "message"), [([], "hello"), (EXAMPLES, "?!"), (EXAMPLES, "")])
def test_nothing_to_match_returns_nothing(examples, message):
    assert retrieve(examples, message) == []


def test_works_on_text_outside_ascii():
    example = Example("où est le café", "là-bas")
    assert retrieve([example], "le café")[0].example is example
