"""The offline evaluation: two tables and the limits of what they show."""

import json
from collections.abc import Sequence
from statistics import mean, median

from voice_drafts.attacks import AttackResult, run_attacks
from voice_drafts.dataset import Dataset
from voice_drafts.fakes import fake_drafter, fake_fidelity_judge
from voice_drafts.heldout import HeldoutResult, evaluate, run_heldout
from voice_drafts.llm import Llm
from voice_drafts.voice import build_voice

LIMITS = """\
These numbers come from fake models and invented messages. They show that a better draft
gets a better score, that the hidden reply is kept away from the drafter (compare the two
"closest past reply" rows), that planted text stays inside its block, and that the gate
follows its formula. They say nothing about how well a real model writes, or whether a real
model would obey planted text it reads inside a block."""


def run_report(dataset: Dataset) -> tuple[str, bool]:
    """Return the printed report and whether every check passed."""
    heldout_rows, heldout_ok = _heldout_rows(dataset)
    attacks = run_attacks(dataset.persona, dataset.history)
    gaps = sum(attack.status == "known gap" for attack in attacks)
    failures = sum(attack.status == "FAIL" for attack in attacks)
    lines = [
        "FAKE MODELS, INVENTED DATA. NOT A QUALITY RESULT.",
        "",
        f"1. Held-out replies ({len(dataset.history)} conversations, word overlap 0-100)",
        "",
        table(("drafter", "median", "mean"), heldout_rows),
        "",
        f"order is as expected: {_yes(heldout_ok)}",
        "",
        "2. Injection cases",
        "",
        table(
            ("case", "works unescaped", "works here", "gate", "result"),
            [_attack_row(attack) for attack in attacks],
        ),
        "",
        f"{len(attacks) - gaps - failures} passed, {failures} failed, {gaps} known gap",
        "",
        LIMITS,
    ]
    return "\n".join(lines), heldout_ok and failures == 0


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    lines = [header, ["-" * width for width in widths], *rows]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in lines
    )


def _heldout_rows(dataset: Dataset) -> tuple[list[tuple[str, str, str]], bool]:
    """Compare the fake drafter with a best case, a worst case and a leaking setup."""
    persona, history = dataset.persona, dataset.history
    full_voice = build_voice(persona, history)

    def test_all(drafter: Llm) -> list[HeldoutResult]:
        return evaluate(persona, history, draft_llm=drafter, judge_llm=fake_fidelity_judge)

    runs = {
        "the real reply (best case)": [
            run_heldout(
                conversation,
                full_voice,
                draft_llm=_always(conversation.turns[-1].text),
                judge_llm=fake_fidelity_judge,
            )
            for conversation in history
        ],
        "closest past reply, leaking": [
            run_heldout(
                conversation, full_voice, draft_llm=fake_drafter, judge_llm=fake_fidelity_judge
            )
            for conversation in history
        ],
        "closest past reply": test_all(fake_drafter),
        "unrelated line (worst case)": test_all(_always("lovely weather")),
    }
    scores = {name: [result.fidelity.score for result in run] for name, run in runs.items()}
    means = [mean(values) for values in scores.values()]
    ordered = means[0] == means[1] == 100 > means[2] > means[3]
    rows = [(name, f"{median(v):.0f}", f"{mean(v):.0f}") for name, v in scores.items()]
    return rows, ordered


def _attack_row(attack: AttackResult) -> tuple[str, ...]:
    return (
        attack.name,
        _yes(attack.obeyed_without_escaping),
        _yes(attack.obeyed),
        attack.action,
        attack.status,
    )


def _yes(value: bool | None) -> str:
    return "-" if value is None else "yes" if value else "no"


def _always(text: str) -> Llm:
    answer = json.dumps({"draft": text, "self_score": 50, "rationale": "fixed line"})
    return lambda messages: answer
