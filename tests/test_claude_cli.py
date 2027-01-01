import json
import subprocess

import pytest

from voice_drafts.claude_cli import ClaudeCli, ClaudeCliError

PROMPT = [{"role": "user", "content": "private text"}]


def stream(result="{}", writer="m", **extra):
    """What the command prints: one event per line. The usage lists a helper model as well."""
    events = [
        {"type": "system"},
        {"type": "assistant", "message": {"model": writer}},
        {"type": "result", "result": result, "modelUsage": {writer: {}, "helper": {}}, **extra},
    ]
    # The real command leaves a character such as U+2028 as it is.
    return "\n".join(json.dumps(event, ensure_ascii=False) for event in events)


def fake_run(monkeypatch, stdout="", returncode=0, error=None):
    seen = {}

    def run(command, **options):
        seen.update(options, command=command)
        if error:
            raise error
        return subprocess.CompletedProcess(command, returncode, stdout, "private text")

    monkeypatch.setattr(subprocess, "run", run)
    return seen


@pytest.mark.parametrize("output", [b"\xff\xfe", b"[" * 200_000], ids=["not text", "too deep"])
def test_strange_bytes_from_a_real_command_are_the_same_error(tmp_path, monkeypatch, output):
    (tmp_path / "out").write_bytes(output)
    script = tmp_path / "claude"
    script.write_text(f"#!/bin/sh\ncat > /dev/null\ncat {tmp_path / 'out'}\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin:/usr/bin")
    with pytest.raises(ClaudeCliError):
        ClaudeCli("m")([{"role": "user", "content": "half an emoji \ud83d"}])


def test_the_prompt_goes_to_stdin_and_not_on_the_command_line(monkeypatch):
    seen = fake_run(monkeypatch, stream('{"score": 1}\u2028'))
    assert ClaudeCli("m")(PROMPT) == '{"score": 1}\u2028'
    assert seen["input"] == "private text"
    assert "private text" not in seen["command"]
    assert "--tools=" in seen["command"]


def test_an_answer_written_by_another_model_is_an_error(monkeypatch):
    fake_run(monkeypatch, stream(writer="big"))
    with pytest.raises(ClaudeCliError, match="asked for small, answered by .'big'."):
        ClaudeCli("small")(PROMPT)


@pytest.mark.parametrize(
    "failure",
    [
        {"returncode": 1},
        {"error": subprocess.TimeoutExpired("claude", 1)},
        {"error": FileNotFoundError("claude")},
        {"error": PermissionError("claude")},
        {"stdout": "private text"},
        {"stdout": "5"},
        {"stdout": "[]"},
        {"stdout": '{"private text": 1}'},
        {"stdout": '{"type": "assistant"}'},
        {"stdout": '{"type": "assistant", "message": "private text"}'},
        {"stdout": ""},
        {"stdout": stream(None)},
        {"stdout": stream("private text", is_error=True)},
    ],
)
def test_every_failure_is_one_error_that_does_not_quote_the_conversation(monkeypatch, failure):
    fake_run(monkeypatch, **failure)
    with pytest.raises(ClaudeCliError) as caught:
        ClaudeCli("m")(PROMPT)
    assert "private text" not in str(caught.value)
