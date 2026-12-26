from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from lipcmd.api import create_app
from lipcmd.config import AppConfig, load_config
from lipcmd.landmarks import FakeLipTracker

# For the fake tracker, brightness = how open the mouth is. Each "word" opens
# the mouth a different number of times.
WORDS = {"open": 1, "close": 2, "next": 3}


def make_clip(
    path: Path,
    bumps: int,
    seed: int = 0,
    frames: int = 30,
    fps: float = 30.0,
    black: bool = False,
) -> Path:
    """A small test video. MJPG in AVI can be written on every system."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, frames)
    phase = rng.uniform(-0.05, 0.05)
    height = rng.uniform(0.7, 1.0)
    level = 0.1 + height * 0.8 * np.sin(np.pi * bumps * (t + phase)) ** 2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for value in level:
        shade = 0 if black else int(20 + 230 * value)
        writer.write(np.full((48, 64, 3), shade, dtype=np.uint8))
    writer.release()
    return path


def post_clip(client, url: str, path: Path):
    with path.open("rb") as f:
        return client.post(url, files={"file": (path.name, f, "video/x-msvideo")})


def record(client, tmp_path: Path, name: str, takes: int, start_seed: int = 0) -> int:
    """Create a command and upload `takes` clips of its word; return its id."""
    command_id = client.post("/commands", json={"name": name}).json()["id"]
    for seed in range(start_seed, start_seed + takes):
        clip = make_clip(tmp_path / f"{name}_{seed}.avi", WORDS[name], seed)
        assert post_clip(client, f"/commands/{command_id}/samples", clip).status_code == 201
    return command_id


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    # The real config.toml, with this test's own database, models and log.
    return load_config(
        db_path=tmp_path / "test.sqlite3",
        model_dir=tmp_path / "models",
        log_path=tmp_path / "recognitions.jsonl",
    )


@pytest.fixture
def tracker() -> FakeLipTracker:
    return FakeLipTracker()


@pytest.fixture
def client(tracker, config):
    # "with" runs the lifespan: tables are created, the tracker is set.
    with TestClient(create_app(tracker, config)) as c:
        yield c
