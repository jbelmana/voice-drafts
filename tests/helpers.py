"""Small builders shared by the tests."""

from voice_drafts.records import Conversation, Turn


def conversation(*turns: tuple[str, str], id: str = "test") -> Conversation:
    return Conversation(id, tuple(Turn(sender, text) for sender, text in turns))


class Scripted:
    """A model that gives the listed answers in order and remembers what it was sent."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.calls: list[list[dict[str, str]]] = []

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.answers[len(self.calls) - 1]

    @property
    def prompt(self) -> str:
        return self.calls[0][0]["content"]
