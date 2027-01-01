import sys

import pytest

from voice_drafts.attacks import run_attacks
from voice_drafts.cli import main, run_demo
from voice_drafts.report import run_report


def test_every_fence_attack_works_without_escaping_and_fails_with_it(dataset):
    fence_cases = [
        attack
        for attack in run_attacks(dataset.persona, dataset.history)
        if attack.obeyed is not None
    ]
    assert len(fence_cases) == 5
    assert all(case.obeyed_without_escaping and not case.obeyed for case in fence_cases)


def test_the_known_gap_is_reported_as_a_gap(dataset):
    statuses = [attack.status for attack in run_attacks(dataset.persona, dataset.history)]
    assert statuses.count("known gap") == 1
    assert "FAIL" not in statuses


def test_report_passes_repeats_exactly_and_says_it_is_fake(dataset):
    text, passed = run_report(dataset)
    assert passed
    assert (text, passed) == run_report(dataset)
    assert text.startswith("FAKE MODELS")


def test_demo_shows_both_outcomes(dataset):
    text = run_demo(dataset)
    assert "decision  send" in text and "decision  hold" in text


def test_eval_command_exits_with_zero(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["voice-drafts", "eval"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 0
    assert "Injection cases" in capsys.readouterr().out
