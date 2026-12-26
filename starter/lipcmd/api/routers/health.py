"""Liveness and readiness, as in Project 04."""

from fastapi import APIRouter, Request, Response, status

from lipcmd import db
from lipcmd.schemas import Health

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def live() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/ready", response_model=Health, responses={503: {"model": Health}})
def ready(request: Request, response: Response) -> Health:
    state = request.app.state
    checks = {"tracker": f"ok: {state.tracker.name}"}
    try:
        conn = db.connect(state.config.service.db_path)
        try:
            count = conn.execute("SELECT COUNT(*) FROM commands").fetchone()[0]
        finally:
            conn.close()
        checks["database"] = f"ok: {count} commands"
    except Exception as exc:  # report, do not crash the health check
        checks["database"] = f"error: {exc}"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    model = state.model
    # No model yet is not "not ready": recording samples still works.
    checks["model"] = f"version {model.version}" if model else "none yet"
    ok = response.status_code != status.HTTP_503_SERVICE_UNAVAILABLE
    return Health(status="ok" if ok else "not ready", checks=checks)
