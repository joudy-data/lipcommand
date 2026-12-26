"""Recognise one clip: which command did the lips say?"""

import time
from pathlib import Path

from fastapi import APIRouter, UploadFile

from lipcmd import service
from lipcmd.api.deps import ConfigDep, LogDep, ModelDep, TrackerDep
from lipcmd.schemas import RecognitionOut

router = APIRouter(tags=["recognize"])


@router.post(
    "/recognize",
    response_model=RecognitionOut,
    responses={409: {"description": "No model yet"}, 413: {}, 415: {}, 422: {}},
)
def recognize(
    file: UploadFile,
    model: ModelDep,
    config: ConfigDep,
    tracker: TrackerDep,
    log: LogDep,
) -> RecognitionOut:
    start = time.perf_counter()
    suffix = Path(file.filename or "").suffix or ".webm"
    track = service.track_upload(file.file, suffix, config, tracker)
    prediction = service.recognize(track, model, config)
    ms = round((time.perf_counter() - start) * 1000, 1)
    log.write(
        {
            "time": round(time.time()),
            "command": prediction.label,
            "confidence": round(prediction.confidence, 3),
            "model_version": model.version,
            "ms": ms,
        }
    )
    return RecognitionOut(
        command=prediction.label,
        confidence=round(prediction.confidence, 3),
        scores=prediction.scores,
        model_version=model.version,
        frames=len(track.points),
        face_ratio=round(track.face_ratio, 3),
        ms=ms,
    )
