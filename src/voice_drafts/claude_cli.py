"""A real model, reached through the Claude Code command line.

It uses whatever sign-in `claude` already has. Nothing in this repo reads or stores a key.
"""

import json
import subprocess
from dataclasses import dataclass, field

from voice_drafts.llm import Messages

SYSTEM = "You do one step of a program. Reply with only the JSON object the prompt asks for."


class ClaudeCliError(RuntimeError):
    """The command failed or gave no answer. The text never includes the prompt."""


@dataclass(eq=False)
class ClaudeCli:
    """An Llm that runs `claude --print` once per call."""

    model: str
    timeout: float = 120.0
    models_used: set[str] = field(default_factory=set)
    """What the command reports. It can include a small extra call the command makes itself."""

    def __call__(self, messages: Messages) -> str:
        try:
            done = subprocess.run(
                self._command(),
                input=_as_text(messages),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ClaudeCliError(f"no answer in {self.timeout:g} seconds") from None
        if done.returncode != 0:
            raise ClaudeCliError(f"claude exited with {done.returncode}")
        reply = json.loads(done.stdout)
        used = set(reply.get("modelUsage", {}))
        if self.model not in used:  # a name can be mapped to a different model
            raise ClaudeCliError(f"asked for {self.model}, got {', '.join(sorted(used))}")
        self.models_used |= used
        return str(reply["result"])

    def _command(self) -> list[str]:
        """No tools, settings or MCP servers, so the model sees the prompt and nothing else."""
        return [
            "claude",
            "--print",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--output-format=json",
            f"--model={self.model}",
            f"--system-prompt={SYSTEM}",
            "--setting-sources=",
            "--tools=",
        ]


def _as_text(messages: Messages) -> str:
    """Send the first prompt as it is. Only a retry has more than one message."""
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n\n".join(f"[{message['role']}]\n{message['content']}" for message in messages)
