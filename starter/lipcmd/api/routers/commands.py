"""Create, read, update and delete commands."""

import sqlite3

from fastapi import APIRouter, HTTPException, Response, status

from lipcmd import db
from lipcmd.api.deps import DbDep
from lipcmd.errors import DuplicateName
from lipcmd.schemas import CommandCreate, CommandOut, CommandUpdate

router = APIRouter(prefix="/commands", tags=["commands"])


def command_out(row: sqlite3.Row) -> CommandOut:
    base = f"/commands/{row['id']}"
    return CommandOut(
        id=row["id"],
        name=row["name"],
        enabled=bool(row["enabled"]),
        samples=row["samples"],
        created_at=row["created_at"],
        links={"self": base, "samples": f"{base}/samples"},
    )


def found(row: sqlite3.Row | None, command_id: int) -> sqlite3.Row:
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"No command with id {command_id}"
        )
    return row


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=CommandOut,
    responses={409: {"description": "A command with this name exists"}},
)
def create_command(
    body: CommandCreate, conn: DbDep, response: Response
) -> CommandOut:
    try:
        row = db.create_command(conn, body.name)
    except DuplicateName as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    out = command_out(row)
    response.headers["Location"] = out.links["self"]
    return out


@router.get("", response_model=list[CommandOut])
def list_commands(conn: DbDep) -> list[CommandOut]:
    return [command_out(row) for row in db.list_commands(conn)]


@router.get("/{command_id}", response_model=CommandOut)
def get_command(command_id: int, conn: DbDep) -> CommandOut:
    return command_out(found(db.get_command(conn, command_id), command_id))


@router.patch(
    "/{command_id}",
    response_model=CommandOut,
    responses={409: {"description": "A command with this name exists"}},
)
def update_command(command_id: int, body: CommandUpdate, conn: DbDep) -> CommandOut:
    found(db.get_command(conn, command_id), command_id)
    changes = body.model_dump(exclude_unset=True)       # only what the client sent
    if "name" in changes and changes["name"] is None:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "name cannot be null"
        )
    try:
        row = db.update_command(conn, command_id, changes)
    except DuplicateName as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    return command_out(row)


@router.delete("/{command_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_command(command_id: int, conn: DbDep) -> None:
    if not db.delete_command(conn, command_id):
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"No command with id {command_id}"
        )
