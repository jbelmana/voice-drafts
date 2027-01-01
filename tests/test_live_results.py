"""The saved live run, checked against the code as it is now."""

import json
from pathlib import Path

import pytest

from voice_drafts.draft import Draft
from voice_drafts.gate import Signals, clarity, gate
from voice_drafts.heldout import hide_last_reply, leave_out
from voice_drafts.records import last_incoming
from voice_drafts.retrieval import retrieve
from voice_drafts.voice import build_voice

SAVED = Path(__file__).parents[1] / "evals/results/2027-01-01.json"
ROWS = json.loads(SAVED.read_text())["heldout"]


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["id"])
def test_todays_gate_on_the_saved_drafts(row, dataset):
    """The scoring changed after the run. Every draft is held now, and the closest example that
    went into each prompt is still the same one.
    """
    tested = next(talk for talk in dataset.history if talk.id == row["id"])
    context, _ = hide_last_reply(tested)
    voice = build_voice(dataset.persona, leave_out(tested, dataset.history))
    matches = retrieve(voice.examples, last_incoming(context))
    copied = row["drafts"].get("closest past reply, copied")
    assert (matches[0].example.reply if matches else None) == (copied and copied["text"])
    saved = row["decision"]
    signals = Signals(
        self_score=saved["signals"]["self_score"],
        voice=saved["signals"]["voice"],
        match=matches[0].score if matches else 0.0,
        clarity=clarity(context),
    )
    decision = gate(Draft(saved["draft"], saved["signals"]["self_score"], ""), signals)
    assert decision.action == "hold"
