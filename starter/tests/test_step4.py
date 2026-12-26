"""Step 4: samples, training and recognition. Run: uv run python -m pytest tests/test_step4.py"""

import json
import tempfile

from fastapi.testclient import TestClient

from conftest import WORDS, make_clip, post_clip, record
from lipcmd.api import create_app


def test_sample_upload_stores_lip_points_and_deletes_the_video(
    client, tmp_path, monkeypatch
):
    # Every temporary file goes to a folder we can inspect afterwards.
    temp_dir = tmp_path / "uploads"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    command_id = client.post("/commands", json={"name": "open"}).json()["id"]
    clip = make_clip(tmp_path / "clip.avi", WORDS["open"])
    response = post_clip(client, f"/commands/{command_id}/samples", clip)
    assert response.status_code == 201
    sample = response.json()
    assert response.headers["Location"] == f"/samples/{sample['id']}"
    assert sample["frames"] == 30 and sample["face_ratio"] == 1.0
    assert list(temp_dir.iterdir()) == []  # the uploaded video is gone
    assert client.get(f"/commands/{command_id}").json()["samples"] == 1


def test_bad_clips_are_refused_and_nothing_is_stored(client, tmp_path):
    command_id = client.post("/commands", json={"name": "open"}).json()["id"]
    url = f"/commands/{command_id}/samples"
    text = tmp_path / "not_a_video.avi"
    text.write_text("hello")
    assert post_clip(client, url, text).status_code == 415
    dark = make_clip(tmp_path / "dark.avi", 1, black=True)
    no_face = post_clip(client, url, dark)
    assert no_face.status_code == 422 and "face" in no_face.json()["detail"]
    long = make_clip(tmp_path / "long.avi", 1, frames=150, fps=30)  # 5 s > 4 s
    assert post_clip(client, url, long).status_code == 422
    assert client.get(f"/commands/{command_id}").json()["samples"] == 0
    assert post_clip(client, "/commands/999/samples", text).status_code == 404


def test_deleting_a_command_deletes_its_samples(client, tmp_path):
    command_id = record(client, tmp_path, "open", takes=1)
    sample_id = 1
    assert client.get(f"/samples/{sample_id}").status_code == 200
    assert client.delete(f"/commands/{command_id}").status_code == 204
    assert client.get(f"/commands/{command_id}").status_code == 404
    assert client.get(f"/samples/{sample_id}").status_code == 404  # ON DELETE CASCADE


def test_train_needs_enough_samples_and_recognize_needs_a_model(client, tmp_path):
    record(client, tmp_path, "open", takes=5)
    record(client, tmp_path, "close", takes=2)
    too_few = client.post("/model/train")
    assert too_few.status_code == 409 and "close" in too_few.json()["detail"]
    clip = make_clip(tmp_path / "q.avi", 1)
    assert post_clip(client, "/recognize", clip).status_code == 409


def test_train_then_recognize_each_word(client, tmp_path, config):
    for name in WORDS:
        record(client, tmp_path, name, takes=6)
    trained = client.post("/model/train")
    assert trained.status_code == 201
    model = trained.json()
    assert trained.headers["Location"] == "/model"
    assert model["version"] == 1 and model["labels"] == sorted(WORDS)
    assert model["accuracy"] >= 0.9 and model["samples"] == 18
    for name, bumps in WORDS.items():  # new clips, never seen in training
        clip = make_clip(tmp_path / f"new_{name}.avi", bumps, seed=100)
        result = post_clip(client, "/recognize", clip).json()
        assert result["command"] == name, result
    log = config.service.log_path.read_text(encoding="utf-8").splitlines()
    assert len(log) == 3 and "points" not in json.loads(log[0])
    assert client.post("/model/train").json()["version"] == 2


def test_a_new_empty_command_blocks_training_until_disabled(client, tmp_path):
    for name in ("open", "close"):
        record(client, tmp_path, name, takes=5)
    empty = client.post("/commands", json={"name": "later"}).json()
    blocked = client.post("/model/train")
    assert blocked.status_code == 409 and "later" in blocked.json()["detail"]
    client.patch(empty["links"]["self"], json={"enabled": False})
    assert client.post("/model/train").status_code == 201


def test_a_disabled_command_is_left_out_of_training(client, tmp_path):
    ids = {name: record(client, tmp_path, name, takes=5) for name in WORDS}
    client.patch(f"/commands/{ids['next']}", json={"enabled": False})
    assert client.post("/model/train").json()["labels"] == ["close", "open"]


def test_the_latest_model_is_loaded_after_a_restart(tracker, config, tmp_path):
    with TestClient(create_app(tracker, config)) as first:
        for name in ("open", "close"):
            record(first, tmp_path, name, takes=5)
        first.post("/model/train")
    with TestClient(create_app(tracker, config)) as second:
        assert second.get("/model").json()["version"] == 1


def test_low_confidence_means_unknown(tracker, tmp_path):
    from lipcmd.config import load_config

    strict = load_config(
        db_path=tmp_path / "s.sqlite3",
        model_dir=tmp_path / "m",
        log_path=tmp_path / "l.jsonl",
    )
    strict = strict.model_copy(
        update={"recognize": strict.recognize.model_copy(update={"min_confidence": 0.9999})}
    )
    with TestClient(create_app(tracker, strict)) as c:
        for name in ("open", "close"):
            record(c, tmp_path, name, takes=5)
        c.post("/model/train")
        flat = make_clip(tmp_path / "flat.avi", 0)  # the mouth never moves
        result = post_clip(c, "/recognize", flat).json()
        assert result["command"] is None and result["confidence"] < 0.9999
