"""The steps the API, record.py and evaluate.py share. No HTTP here."""

import sqlite3
from pathlib import Path

import numpy as np

from lipcmd import db
from lipcmd.classifier import CommandModel, Prediction, check_counts, train_model
from lipcmd.config import AppConfig, FeaturesConfig
from lipcmd.features import to_vector
from lipcmd.landmarks import LipTrack, LipTracker
from lipcmd.video import read_upload


def track_upload(
    stream, suffix: str, config: AppConfig, tracker: LipTracker
) -> LipTrack:
    """Uploaded bytes -> lip track. The video is deleted inside read_upload."""
    clip = read_upload(
        stream,
        suffix,
        config.service.max_upload_bytes,
        config.service.max_clip_seconds,
    )
    return tracker.track(clip.frames, clip.fps)


def vectors(
    tracks: dict[str, list[np.ndarray]], features: FeaturesConfig
) -> dict[str, list[np.ndarray]]:
    return {
        name: [to_vector(t, features.steps, features.trim) for t in items]
        for name, items in tracks.items()
    }


def train_and_save(conn: sqlite3.Connection, config: AppConfig) -> CommandModel:
    """Train on every enabled command, save the file, record the version."""
    # Every enabled command must be ready, even one with no samples at all:
    # disable a command (PATCH) to leave it out on purpose.
    counts = {
        row["name"]: row["samples"] for row in db.list_commands(conn) if row["enabled"]
    }
    check_counts(counts, config.training.min_samples)
    version = db.next_version(conn)
    model = train_model(
        vectors(db.tracks_by_command(conn), config.features),
        version,
        config.training.min_samples,
        config.training.folds,
    )
    path = config.service.model_dir / f"model_v{version}.npz"
    model.save(path)
    db.add_model(conn, version, path, model.labels, model.info)
    return model


def load_latest(conn: sqlite3.Connection) -> CommandModel | None:
    row = db.latest_model(conn)
    if row is None or not Path(row["path"]).exists():
        return None
    return CommandModel.load(Path(row["path"]))


def recognize(track: LipTrack, model: CommandModel, config: AppConfig) -> Prediction:
    vector = to_vector(track.points, config.features.steps, config.features.trim)
    return model.predict(vector, config.recognize.min_confidence)
