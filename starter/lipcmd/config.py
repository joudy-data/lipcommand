"""Settings from config.toml, checked by Pydantic before anything starts."""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lipcmd import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config.toml"


class Strict(BaseModel):
    # A typo such as "min_samles" is an error, not a silently ignored key.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ServiceConfig(Strict):
    db_path: Path
    model_dir: Path
    log_path: Path
    max_upload_bytes: int = Field(gt=0)
    max_clip_seconds: float = Field(gt=0, le=10)

    @field_validator("db_path", "model_dir", "log_path")
    @classmethod
    def relative_to_project(cls, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


class LandmarksConfig(Strict):
    model_url: str
    model_sha256: str = Field(min_length=64, max_length=64)
    model_path: Path
    min_face_ratio: float = Field(ge=0.0, le=1.0)

    @field_validator("model_path")
    @classmethod
    def relative_to_project(cls, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


class FeaturesConfig(Strict):
    steps: int = Field(ge=4, le=64)
    trim: bool = False


class TrainingConfig(Strict):
    min_samples: int = Field(ge=2, le=100)
    folds: int = Field(ge=2, le=10)


class RecognizeConfig(Strict):
    min_confidence: float = Field(ge=0.0, le=1.0)


class AppConfig(Strict):
    service: ServiceConfig
    landmarks: LandmarksConfig
    features: FeaturesConfig
    training: TrainingConfig
    recognize: RecognizeConfig


def load_config(path: Path = CONFIG_PATH, **service_overrides) -> AppConfig:
    """Read the TOML file, apply overrides, validate everything at once."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    # Tests and tools override single values, for example
    # load_config(db_path=tmp_path / "test.sqlite3").
    data.setdefault("service", {}).update(service_overrides)
    return AppConfig.model_validate(data)
