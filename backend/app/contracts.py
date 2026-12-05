"""Strict public wire schemas and the validated, training-produced artifact schema."""
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CLASSES = ("airplane", "car", "rocket")
MODEL_ID = "cnn_classifier"
CONTRACT_VERSION = "1"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
# Base64 expansion plus bounded JSON overhead. Also enforced for chunked bodies.
MAX_REQUEST_BYTES = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 16384


class StrictModel(BaseModel):
    """Reject unknown fields, coercions, NaN and infinities."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class InputSpec(StrictModel):
    width: Literal[224] = 224
    height: Literal[224] = 224
    channels: Literal[3] = 3
    format: Literal["png"] = "png"
    mean: tuple[Literal[0.485], Literal[0.456], Literal[0.406]] = (0.485, 0.456, 0.406)
    std: tuple[Literal[0.229], Literal[0.224], Literal[0.225]] = (0.229, 0.224, 0.225)


Score = Annotated[float, Field(ge=0, le=1, strict=True)]


class Metrics(StrictModel):
    val_accuracy: Score
    test_accuracy: Score


class ModelInfo(StrictModel):
    id: Literal["cnn_classifier"] = MODEL_ID
    architecture: Literal["resnet18"] = "resnet18"
    version: str = Field(min_length=1, max_length=128, strict=True)
    classes: tuple[Literal["airplane"], Literal["car"], Literal["rocket"]] = CLASSES
    input: InputSpec = Field(default_factory=InputSpec)
    metrics: Metrics
    trained_at: datetime

    @model_validator(mode="after")
    def timezone_required(self) -> "ModelInfo":
        if self.trained_at.tzinfo is None or self.trained_at.utcoffset() is None:
            raise ValueError("trained_at must include a timezone")
        return self


class Metadata(ModelInfo):
    """All fields below (including defaults above) must be present in the file."""
    contract_version: Literal["1"]
    data_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int = Field(strict=True, ge=0, le=4294967295)


class PredictRequest(StrictModel):
    image: str = Field(strict=True)
    model: str = Field(strict=True)
    contract_version: str = Field(strict=True)


class Probabilities(StrictModel):
    airplane: Score
    car: Score
    rocket: Score


class Timing(StrictModel):
    preprocess_ms: float = Field(ge=0, strict=True)
    inference_ms: float = Field(ge=0, strict=True)
    total_ms: float = Field(ge=0, strict=True)


class Prediction(StrictModel):
    predicted_class: Literal["airplane", "car", "rocket"]
    confidence: Score
    probabilities: Probabilities
    model: Literal["cnn_classifier"] = MODEL_ID
    model_version: str = Field(min_length=1)
    contract_version: Literal["1"] = CONTRACT_VERSION
    timing: Timing

    @model_validator(mode="after")
    def consistent(self) -> "Prediction":
        values = self.probabilities.model_dump()
        if abs(sum(values.values()) - 1.0) > 1e-5:
            raise ValueError("Probabilities must sum to one")
        if self.confidence != values[self.predicted_class] or self.confidence != max(values.values()):
            raise ValueError("Class and confidence must match argmax")
        if self.timing.total_ms + 1e-6 < self.timing.preprocess_ms + self.timing.inference_ms:
            raise ValueError("Total timing cannot be shorter than its components")
        return self


class Health(StrictModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    contract_version: Literal["1"] = CONTRACT_VERSION


class Models(StrictModel):
    models: list[ModelInfo]


ErrorCode = Literal["invalid_image", "image_too_large", "unknown_model", "contract_mismatch", "model_not_loaded", "internal"]


class ErrorDetail(StrictModel):
    code: ErrorCode
    message: str


class ErrorEnvelope(StrictModel):
    error: ErrorDetail
