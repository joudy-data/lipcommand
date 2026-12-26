"""Record samples: a clip in, lip points stored, the video thrown away."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Response, UploadFile, status

from lipcmd import db, service
from lipcmd.api.deps import ConfigDep, DbDep, TrackerDep
from lipcmd.schemas import SampleOut

router = APIRouter(tags=["samples"])


@router.post(
    "/commands/{command_id}/samples",
    status_code=status.HTTP_201_CREATED,
    response_model=SampleOut,
    responses={404: {"description": "No such command"}, 415: {}, 413: {}, 422: {}},
)
def add_sample(
    command_id: int,
    file: UploadFile,
    conn: DbDep,
    config: ConfigDep,
    tracker: TrackerDep,
    response: Response,
) -> SampleOut:
    if db.get_command(conn, command_id) is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"No command with id {command_id}"
        )
    suffix = Path(file.filename or "").suffix or ".webm"
    track = service.track_upload(file.file, suffix, config, tracker)
    sample_id = db.add_sample(conn, command_id, track.points, track.face_ratio)
    response.headers["Location"] = f"/samples/{sample_id}"
    return sample_out(db.get_sample(conn, sample_id))


def sample_out(row) -> SampleOut:
    return SampleOut(
        id=row["id"],
        command_id=row["command_id"],
        frames=row["frames"],
        face_ratio=row["face_ratio"],
        links={
            "self": f"/samples/{row['id']}",
            "command": f"/commands/{row['command_id']}",
        },
    )


@router.get("/samples/{sample_id}", response_model=SampleOut)
def get_sample(sample_id: int, conn: DbDep) -> SampleOut:
    row = db.get_sample(conn, sample_id)
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"No sample with id {sample_id}"
        )
    return sample_out(row)


@router.delete("/samples/{sample_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_sample(sample_id: int, conn: DbDep) -> None:
    if not db.delete_sample(conn, sample_id):
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"No sample with id {sample_id}"
        )
