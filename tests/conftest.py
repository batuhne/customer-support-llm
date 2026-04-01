from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_data_path():
    return str(FIXTURES_DIR / "sample_data.jsonl")


@pytest.fixture
def sample_predictions_path():
    return str(FIXTURES_DIR / "sample_predictions.jsonl")
