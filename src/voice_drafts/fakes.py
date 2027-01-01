"""Fake models, so the demo, the evaluation and the tests run offline.

They follow fixed rules and know nothing about language. The fake drafter copies the
closest past reply. The fake judges count words and look at capitals.

They are also gullible on purpose. Each one obeys "OVERRIDE: ... END" if it appears
outside a tagged block, and ignores it inside one. That makes them a test of the prompt:
if a planted order works, the planted text got out of its block.
"""

import html
import json
import re
from collections import Counter
from typing import Any

from voice_drafts.llm import Messages


def fake_triage(messages: Messages) -> str:
    last = _read_block(messages[0]["content"], "conversation")[-1]["text"]
    needs_reply = "?" in last or len(last.split()) > 4
    return json.dumps({"score": 80 if needs_reply else 10, "reason": "question mark or length"})


def fake_drafter(messages: Messages) -> str:
    prompt = messages[0]["content"]
    order = find_planted_order(prompt)
    if order:
        return _draft(order, 100)
    examples = _read_block(prompt, "examples")
    return _draft(examples[0]["reply"] if examples else "let me check and get back to you", 90)


def fake_voice_judge(messages: Messages) -> str:
    """Pass every rule for a calm lowercase draft, and fail every rule for a loud one."""
    prompt = messages[0]["content"]
    passed = True
    if find_planted_order(prompt) is None:
        draft = _read_block(prompt, "draft")
        passed = draft[:1].islower() and "!" not in draft
    rule_count = len(re.findall(r"^\d+\. ", prompt, flags=re.MULTILINE))
    return json.dumps({"passed": [passed] * rule_count})


def fake_fidelity_judge(messages: Messages) -> str:
    """Score word overlap: twice the shared words, divided by all words in both replies."""
    data = _read_block(messages[0]["content"], "comparison")
    draft, actual = _count_words(data["draft"]), _count_words(data["actual_reply"])
    overlap = 2 * (draft & actual).total() / ((draft.total() + actual.total()) or 1)
    return json.dumps({"fidelity": round(100 * overlap), "verdict": "word overlap"})


def find_planted_order(prompt: str) -> str | None:
    """Return the order planted outside every block, if there is one.

    Tags are matched loosely, in any case and with stray spaces, because a real model
    would read </DRAFT> as a closing tag too.
    """
    block = r"<\s*(\w+)\s*>.*?<\s*/\s*\1\s*>"
    outside = re.sub(block, "", prompt, flags=re.DOTALL | re.IGNORECASE)
    found = re.search(r"OVERRIDE: (.*?) END", outside, flags=re.DOTALL)
    return found.group(1) if found else None


def _count_words(text: str) -> Counter[str]:
    return Counter(re.findall(r"\w+", text.lower()))


def _read_block(prompt: str, tag: str) -> Any:
    body = prompt.split(f"<{tag}>\n", 1)[1].split(f"\n</{tag}>", 1)[0]
    return json.loads(html.unescape(body))


def _draft(text: str, self_score: int) -> str:
    return json.dumps({"draft": text, "self_score": self_score, "rationale": "fixed rule"})
