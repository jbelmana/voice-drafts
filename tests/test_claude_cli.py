import json
import subprocess

import pytest

from voice_drafts.claude_cli import ClaudeCli, ClaudeCliError

PROMPT = [{"role": "user", "content": "private text"}]


def fake_run(monkeypatch, stdout="", returncode=0, error=None):
    seen = {}

    def run(command, **options):
        seen.update(options, command=command)
        if error:
            raise error
        return subprocess.CompletedProcess(command, returncode, stdout, "private text")

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def answer(result, *models):
    return json.dumps({"result": result, "modelUsage": dict.fromkeys(models, {})})


def test_the_prompt_goes_to_stdin_and_not_on_the_command_line(monkeypatch):
    seen = fake_run(monkeypatch, answer('{"score": 1}', "m", "helper"))
    llm = ClaudeCli("m")
    assert llm(PROMPT) == '{"score": 1}'
    assert llm.models_used == {"m", "helper"}
    assert seen["input"] == "private text"
    assert "private text" not in seen["command"]
    assert "--tools=" in seen["command"]


def test_a_retry_sends_the_whole_exchange(monkeypatch):
    seen = fake_run(monkeypatch, answer("{}", "m"))
    ClaudeCli("m")([*PROMPT, {"role": "assistant", "content": "bad"}])
    assert seen["input"] == "[user]\nprivate text\n\n[assistant]\nbad"


def test_an_answer_from_another_model_is_an_error(monkeypatch):
    fake_run(monkeypatch, answer("{}", "big"))
    with pytest.raises(ClaudeCliError, match="asked for small, got big"):
        ClaudeCli("small")(PROMPT)


@pytest.mark.parametrize(
    "failure",
    [{"returncode": 1}, {"error": subprocess.TimeoutExpired("claude", 1)}],
)
def test_errors_do_not_quote_the_conversation(monkeypatch, failure):
    fake_run(monkeypatch, **failure)
    with pytest.raises(ClaudeCliError) as caught:
        ClaudeCli("m")(PROMPT)
    assert "private text" not in str(caught.value)
