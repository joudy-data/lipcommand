"""Dependencies: small functions FastAPI calls for each request."""

import sqlite3
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from lipcmd import db
from lipcmd.classifier import CommandModel
from lipcmd.config import AppConfig
from lipcmd.landmarks import LipTracker
from lipcmd.logs import JsonlLogger


def get_config(request: Request) -> AppConfig:
    return request.app.state.config


def get_db(request: Request) -> Iterator[sqlite3.Connection]:
    """One connection per request: commit if it succeeds, roll back if not.

    Used with scope="function" (below): the code after `yield` runs when the
    route returns, before the response is sent. With the default scope it
    would run after the client already has its 201.
    """
    conn = db.connect(request.app.state.config.service.db_path)
    try:
        yield conn
        conn.commit()            # the route finished: keep every change
    except Exception:
        conn.rollback()          # anything failed: keep none of them
        raise
    finally:
        conn.close()


def get_tracker(request: Request) -> LipTracker:
    return request.app.state.tracker


def get_model(request: Request) -> CommandModel:
    """The current model, or 409 until one has been trained."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "No model yet: record samples, then POST /model/train.",
        )
    return model


def get_log(request: Request) -> JsonlLogger:
    return request.app.state.log


ConfigDep = Annotated[AppConfig, Depends(get_config)]
DbDep = Annotated[sqlite3.Connection, Depends(get_db, scope="function")]
TrackerDep = Annotated[LipTracker, Depends(get_tracker)]
ModelDep = Annotated[CommandModel, Depends(get_model)]
LogDep = Annotated[JsonlLogger, Depends(get_log)]
