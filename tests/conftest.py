import pytest

from voice_drafts.dataset import Dataset, load_dataset
from voice_drafts.voice import Voice, build_voice


@pytest.fixture
def dataset() -> Dataset:
    return load_dataset()


@pytest.fixture
def voice(dataset: Dataset) -> Voice:
    return build_voice(dataset.persona, dataset.history)
