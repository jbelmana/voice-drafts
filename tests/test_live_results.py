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
def test_the_gate_still_decides_the_same_on_the_saved_drafts(row, dataset):
    """The match score changed after the run. The real drafts are still there to check it on."""
    tested = next(talk for talk in dataset.history if talk.id == row["id"])
    context, _ = hide_last_reply(tested)
    voice = build_voice(dataset.persona, leave_out(tested, dataset.history))
    matches = retrieve(voice.examples, last_incoming(context))
    saved = row["decision"]
    signals = Signals(
        self_score=saved["signals"]["self_score"],
        voice=saved["signals"]["voice"],
        match=matches[0].score if matches else 0.0,
        clarity=clarity(context),
    )
    decision = gate(Draft(saved["draft"], saved["signals"]["self_score"], ""), signals)
    assert decision.action == saved["action"]
