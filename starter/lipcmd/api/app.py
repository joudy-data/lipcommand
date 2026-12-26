"""Assemble the app: database, lip tracker, latest model, routers, page."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from lipcmd import db, service
from lipcmd.api.routers import commands, health, model, recognize, samples
from lipcmd.config import AppConfig, load_config
from lipcmd.errors import ClipTooLarge, ClipTooLong, InputError, NoFace, NotAVideo
from lipcmd.landmarks import LipTracker, MediaPipeLipTracker
from lipcmd.logs import JsonlLogger

STATIC = Path(__file__).resolve().parents[1] / "static"
ERROR_STATUS = {NotAVideo: 415, ClipTooLarge: 413, ClipTooLong: 422, NoFace: 422}


def load_tracker(config: AppConfig) -> LipTracker:
    path = config.landmarks.model_path
    if not path.exists():
        raise RuntimeError(f"{path} is missing. Run prefetch.py first.")
    return MediaPipeLipTracker(path, config.landmarks.min_face_ratio)


def create_app(
    tracker: LipTracker | None = None, config: AppConfig | None = None
) -> FastAPI:
    config = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.init_db(config.service.db_path)  # creates the tables once
        app.state.config = config
        app.state.tracker = tracker or load_tracker(config)
        app.state.log = JsonlLogger(config.service.log_path)
        conn = db.connect(config.service.db_path)
        try:
            app.state.model = service.load_latest(conn)
        finally:
            conn.close()
        version = app.state.model.version if app.state.model else "none"
        print(f"Tracker {app.state.tracker.name}; model version {version}")
        yield
        app.state.tracker.close()

    app = FastAPI(
        title="LipCommand",
        version="1.0.0",
        summary="Silent commands recognised from lip movement.",
        lifespan=lifespan,
    )
    for router in (health, commands, samples, model, recognize):
        app.include_router(router.router)

    @app.exception_handler(InputError)
    async def input_error(request: Request, exc: InputError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, ERROR_STATUS.get(type(exc), 400))

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
