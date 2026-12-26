"""Step 3: the database and the commands API. Run: uv run python -m pytest tests/test_step3.py"""

import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_clip, post_clip
from lipcmd import db
from lipcmd.api import create_app
from lipcmd.errors import DuplicateName


def test_database_cascade_and_unique_name(tmp_path):
    path = tmp_path / "t.sqlite3"
    db.init_db(path)
    conn = db.connect(path)
    command = db.create_command(conn, "open")
    with pytest.raises(DuplicateName):
        db.create_command(conn, "open")
    sample = db.add_sample(conn, command["id"], np.zeros((5, 40, 2)), 1.0)
    assert db.tracks_by_command(conn)["open"][0].shape == (5, 40, 2)
    assert db.delete_command(conn, command["id"])
    assert db.get_sample(conn, sample) is None  # PRAGMA foreign_keys = ON
    conn.close()


def test_health_without_a_model_is_still_ready(client):
    assert client.get("/health/live").json() == {"status": "alive"}
    ready = client.get("/health/ready").json()
    assert ready["status"] == "ok" and ready["checks"]["model"] == "none yet"


def test_create_command_returns_201_with_location(client):
    response = client.post("/commands", json={"name": "افتح"})
    assert response.status_code == 201
    body = response.json()
    assert response.headers["Location"] == f"/commands/{body['id']}"
    assert body["name"] == "افتح" and body["samples"] == 0 and body["enabled"] is True
    assert client.get(response.headers["Location"]).json() == body


def test_duplicate_name_is_409_and_nothing_changes(client):
    client.post("/commands", json={"name": "open"})
    again = client.post("/commands", json={"name": " open "})  # spaces are stripped
    assert again.status_code == 409
    assert len(client.get("/commands").json()) == 1


def test_patch_changes_only_the_fields_sent(client):
    created = client.post("/commands", json={"name": "open"}).json()
    url = created["links"]["self"]
    renamed = client.patch(url, json={"name": "open it"}).json()
    assert renamed["name"] == "open it" and renamed["enabled"] is True
    disabled = client.patch(url, json={"enabled": False}).json()
    assert disabled["name"] == "open it" and disabled["enabled"] is False


def test_patch_errors(client):
    a = client.post("/commands", json={"name": "open"}).json()["links"]["self"]
    client.post("/commands", json={"name": "close"})
    assert client.patch(a, json={"name": "close"}).status_code == 409
    assert client.patch(a, json={"name": None}).status_code == 422
    assert client.patch(a, json={"colour": "red"}).status_code == 422  # unknown field
    assert client.patch("/commands/999", json={"enabled": False}).status_code == 404


def test_an_error_after_a_write_rolls_the_whole_request_back(
    tracker, config, tmp_path, monkeypatch
):
    def broken(conn, sample_id):
        raise RuntimeError("disk full")  # fails after the INSERT

    with TestClient(create_app(tracker, config), raise_server_exceptions=False) as c:
        command_id = c.post("/commands", json={"name": "open"}).json()["id"]
        monkeypatch.setattr(db, "get_sample", broken)
        clip = make_clip(tmp_path / "clip.avi", 1)
        assert post_clip(c, f"/commands/{command_id}/samples", clip).status_code == 500
        assert c.get(f"/commands/{command_id}").json()["samples"] == 0


def test_the_commit_happens_before_the_response_is_sent(tracker, config, monkeypatch):
    # Make every commit fail. If the commit ran after the response was sent,
    # the client would already hold a 201 for a command that was never saved.
    class FailingCommit(sqlite3.Connection):
        def commit(self):
            raise sqlite3.OperationalError("disk I/O error")

    real_connect = sqlite3.connect
    monkeypatch.setattr(
        db.sqlite3,
        "connect",
        lambda *a, **k: real_connect(*a, factory=FailingCommit, **k),
    )
    with TestClient(create_app(tracker, config), raise_server_exceptions=False) as c:
        response = c.post("/commands", json={"name": "open"})
    assert response.status_code == 500
