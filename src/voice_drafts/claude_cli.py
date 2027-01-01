"""A real model, reached through the Claude Code command line.

It uses whatever sign-in `claude` already has. Nothing in this repo reads or stores a key.
"""

import json
import subprocess
from dataclasses import dataclass
from typing import Any

from voice_drafts.llm import Messages

SYSTEM = "You do one step of a program. Reply with only the JSON object the prompt asks for."


class ClaudeCliError(RuntimeError):
    """The command failed or gave no answer. The text never includes the prompt."""


@dataclass(frozen=True)
class ClaudeCli:
    """An Llm that runs `claude --print` once per call."""

    model: str
    timeout: float = 120.0

    def __call__(self, messages: Messages) -> str:
        prompt = "\n\n".join(message["content"] for message in messages)
        try:
            done = subprocess.run(
                self._command(),
                input=prompt,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ClaudeCliError(f"no answer in {self.timeout:g} seconds") from None
        except OSError:
            raise ClaudeCliError("the `claude` command is missing or won't start") from None
        if done.returncode != 0:
            raise ClaudeCliError(f"claude exited with {done.returncode}")
        return self._read(done.stdout)

    def _read(self, output: str) -> str:
        """Each line is one event. Take the result, and check which model wrote the answer.

        The total usage isn't enough for that. It also lists a small call the command makes
        for itself, sometimes with another model.
        """
        try:
            events = [json.loads(line) for line in output.splitlines() if line.strip()]
            answers = [event for event in events if event["type"] == "assistant"]
            writers = {str(answer["message"]["model"]) for answer in answers}
            result: dict[str, Any] = next((e for e in events if e["type"] == "result"), {})
        except (ValueError, KeyError, TypeError, RecursionError):
            raise ClaudeCliError("claude printed something this can't read") from None
        if result.get("is_error") or not isinstance(result.get("result"), str):
            raise ClaudeCliError("claude reported an error")
        if writers != {self.model}:
            raise ClaudeCliError(f"asked for {self.model}, answered by {sorted(writers)}")
        return str(result["result"])

    def _command(self) -> list[str]:
        """No tools, settings or MCP servers, so the model sees the prompt and nothing else."""
        return [
            "claude",
            "--print",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--output-format=stream-json",
            "--verbose",
            f"--model={self.model}",
            f"--system-prompt={SYSTEM}",
            "--setting-sources=",
            "--tools=",
        ]
