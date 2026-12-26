"""Settings are checked before anything starts."""

import pytest
from pydantic import ValidationError

from lipcmd.config import CONFIG_PATH, load_config


def test_project_config_is_valid():
    config = load_config()
    assert config.features.steps == 16 and config.training.min_samples == 5
    assert config.landmarks.model_path.name == "face_landmarker.task"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("steps = 16 ", "steps = 2 "),  # too few frames to describe a word
        ("min_confidence = 0.6", "min_confidence = 1.6"),  # not a probability
        ("min_samples = 5", "min_samles = 5"),  # typo in a key
        ('model_sha256 = "64184e22', 'model_sha256 = "short" # '),  # not a SHA-256
    ],
)
def test_bad_config_is_rejected(tmp_path, old, new):
    text = CONFIG_PATH.read_text(encoding="utf-8")
    assert old in text  # guard: the test must really change something
    bad = tmp_path / "config.toml"
    bad.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)
