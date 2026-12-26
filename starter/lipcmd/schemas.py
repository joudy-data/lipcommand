"""Request and response shapes of the API."""

from pydantic import BaseModel, ConfigDict, Field


class CommandCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=40, examples=["افتح"])


class CommandUpdate(BaseModel):
    """PATCH body: every field is optional; send only what changes."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str | None = Field(None, min_length=1, max_length=40)
    enabled: bool | None = None


class CommandOut(BaseModel):
    id: int
    name: str
    enabled: bool
    samples: int
    created_at: str
    links: dict[str, str]


class SampleOut(BaseModel):
    id: int
    command_id: int
    frames: int
    face_ratio: float
    links: dict[str, str]


class ModelOut(BaseModel):
    version: int
    labels: list[str]
    accuracy: (
        float  # cross-validated: each sample judged by a model that never saw it
    )
    samples: int
    folds: int
    confusion: list[list[int]]  # rows: true command, columns: predicted
    trained_at: str


class RecognitionOut(BaseModel):
    command: str | None  # None: not confident enough ("unknown")
    confidence: float
    scores: dict[str, float]
    model_version: int
    frames: int
    face_ratio: float
    ms: float


class Health(BaseModel):
    status: str
    checks: dict[str, str]
