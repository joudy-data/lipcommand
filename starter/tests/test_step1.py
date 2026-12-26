"""Step 1: from frames to lip points. Run: uv run python -m pytest tests/test_step1.py"""

import numpy as np
import pytest

from lipcmd.api.app import load_tracker
from lipcmd.config import load_config
from lipcmd.errors import NoFace
from lipcmd.features import active_span, resample, to_vector
from lipcmd.landmarks import EYES, fill_gaps, normalize


def test_normalize_ignores_position_size_and_head_tilt():
    rng = np.random.default_rng(0)
    face = rng.uniform(0, 1, (478, 2))
    face[EYES[0]], face[EYES[1]] = [0.2, 0.5], [0.8, 0.5]
    angle = np.deg2rad(12)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = (face @ turn.T) * 3.0 + [50, 20]  # tilted, bigger, elsewhere
    assert np.allclose(normalize(face), normalize(moved), atol=1e-9)


def test_missing_frames_are_filled_and_too_many_misses_is_no_face():
    a, b = np.zeros((40, 2)), np.ones((40, 2))
    track = fill_gaps([None, a, None, b], min_ratio=0.5)
    assert track.found == 2 and track.face_ratio == 0.5
    assert np.array_equal(track.points[0], a) and np.array_equal(track.points[2], a)
    with pytest.raises(NoFace):
        fill_gaps([None, None, a], min_ratio=0.5)


@pytest.mark.real_model  # needs the model file from prefetch.py
def test_no_face_in_a_grey_video():
    tracker = load_tracker(load_config())
    try:
        with pytest.raises(NoFace):
            tracker.track([np.full((240, 320, 3), 128, np.uint8)] * 5, fps=30)
    finally:
        tracker.close()


def test_resample_keeps_first_and_last_frame():
    track = np.arange(10, dtype=float)[:, None, None] * np.ones((10, 40, 2))
    out = resample(track, 4)
    assert out.shape == (4, 40, 2)
    assert out[0, 0, 0] == 0 and out[-1, 0, 0] == 9


def test_active_span_drops_still_frames():
    still, moving = np.zeros((10, 40, 2)), np.zeros((8, 40, 2))
    moving[:, :, 1] = np.sin(np.linspace(0, np.pi, 8))[:, None]
    track = np.concatenate([still, moving, still])
    span = active_span(track)
    assert 6 <= span.start <= 10 and 18 <= span.stop <= 22
    assert to_vector(track, 16).shape == (16 * 40 * 2,)
