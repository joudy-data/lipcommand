"""Smoke tests with the real MediaPipe model (needs prefetch.py first)."""

import hashlib

import pytest

from lipcmd.config import load_config

pytestmark = pytest.mark.real_model


def test_the_model_file_is_the_one_we_tested():
    config = load_config()
    data = config.landmarks.model_path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == config.landmarks.model_sha256


def test_your_own_recordings_beat_chance_clearly():
    """Uses data/lipcmd.sqlite3 from record.py; skipped until you record."""
    from lipcmd import db, service
    from lipcmd.classifier import train_model

    config = load_config()
    if not config.service.db_path.exists():
        pytest.skip("no recordings yet: run record.py first")
    conn = db.connect(config.service.db_path)
    try:
        tracks = db.tracks_by_command(conn)
    finally:
        conn.close()
    if len(tracks) < 2 or min(len(t) for t in tracks.values()) < 5:
        pytest.skip("record at least 2 commands with 5 takes each")
    model = train_model(service.vectors(tracks, config.features), 0, 5, 5)
    assert model.info["accuracy"] >= 2 / len(tracks)  # twice the chance level
