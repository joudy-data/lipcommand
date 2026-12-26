"""Train a new model version from the recorded samples."""

from fastapi import APIRouter, HTTPException, Request, Response, status

from lipcmd import service
from lipcmd.api.deps import ConfigDep, DbDep, ModelDep
from lipcmd.classifier import CommandModel
from lipcmd.errors import NotEnoughSamples
from lipcmd.schemas import ModelOut

router = APIRouter(prefix="/model", tags=["model"])


def model_out(model: CommandModel) -> ModelOut:
    return ModelOut(
        version=model.version,
        labels=model.labels,
        **{
            k: model.info[k]
            for k in ("accuracy", "samples", "folds", "confusion", "trained_at")
        },
    )


@router.post(
    "/train",
    status_code=status.HTTP_201_CREATED,
    response_model=ModelOut,
    responses={409: {"description": "Not enough samples to train"}},
)
def train(
    request: Request, conn: DbDep, config: ConfigDep, response: Response
) -> ModelOut:
    try:
        model = service.train_and_save(conn, config)
    except NotEnoughSamples as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    request.app.state.model = model       # new requests use the new version
    response.headers["Location"] = "/model"
    return model_out(model)


@router.get(
    "", response_model=ModelOut, responses={409: {"description": "No model yet"}}
)
def current_model(model: ModelDep) -> ModelOut:
    return model_out(model)
