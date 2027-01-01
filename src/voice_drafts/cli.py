"""The two commands: demo and eval."""

import argparse
import sys

from voice_drafts.dataset import Dataset, load_dataset
from voice_drafts.fakes import fake_drafter, fake_triage, fake_voice_judge
from voice_drafts.pipeline import decide
from voice_drafts.report import run_report
from voice_drafts.voice import build_voice


def main() -> None:
    parser = argparse.ArgumentParser(prog="voice-drafts", description=__doc__)
    parser.add_argument("command", choices=["demo", "eval"])
    command = parser.parse_args().command
    dataset = load_dataset()
    if command == "demo":
        print(run_demo(dataset))
        return
    text, passed = run_report(dataset)
    print(text)
    sys.exit(0 if passed else 1)


def run_demo(dataset: Dataset) -> str:
    """Run each demo message through the pipeline and describe what happened."""
    voice = build_voice(dataset.persona, dataset.history)
    blocks = [
        f"Drafting as {dataset.persona.name}, an invented person. The models are fakes, so a\n"
        "draft is a copy of the closest past reply."
    ]
    for conversation in dataset.inbox:
        decision = decide(
            conversation,
            voice,
            triage_llm=fake_triage,
            draft_llm=fake_drafter,
            judge_llm=fake_voice_judge,
        )
        lines = [
            conversation.id,
            f"  message   {conversation.turns[-1].text}",
            f"  draft     {decision.draft.text if decision.draft else '(none)'}",
            f"  decision  {decision.action} ({decision.reason})",
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
