"""One startup load; only validated, explicitly supplied checkpoints are served."""
import hashlib
import json
import logging
from pathlib import Path
from threading import Lock
from typing import Mapping

import torch
from torchvision.models import resnet18

from .contracts import Metadata

logger = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    """Bounded-memory artifact digest shared by serving and training."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_metadata(path: Path) -> Metadata:
    """Validate complete metadata; do not silently supply missing contract fields."""
    if path.stat().st_size > 64 * 1024:
        raise ValueError("Oversized metadata")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set(Metadata.model_fields):
        raise ValueError("Metadata must explicitly contain exactly all documented fields")
    meta = Metadata.model_validate(raw)
    # Nested defaults also must not conceal incomplete preprocessing declarations.
    if set(raw["input"]) != set(type(meta.input).model_fields):
        raise ValueError("Incomplete input specification")
    return meta


class ModelStore:
    """CPU reference implementation. A lock bounds inference concurrency per worker."""
    def __init__(self, path: Path):
        self.path = path
        self.network: torch.nn.Module | None = None
        self.meta: Metadata | None = None
        self._lock = Lock()
        self._load_attempted = False

    @property
    def loaded(self) -> bool:
        return self.network is not None and self.meta is not None

    def load(self) -> None:
        """Fail closed and log the cause. Never download weights or retry per request."""
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            meta = read_metadata(self.path.with_name("model_meta.json"))
            if not 0 < self.path.stat().st_size <= 128 * 1024 * 1024:
                raise ValueError("Invalid checkpoint size")
            if file_sha256(self.path) != meta.checkpoint_sha256:
                raise ValueError("Checkpoint digest mismatch")
            state = torch.load(self.path, map_location="cpu", weights_only=True)
            if not isinstance(state, Mapping) or not state:
                raise ValueError("Expected state_dict")
            if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in state.values()):
                raise ValueError("Invalid or non-finite checkpoint tensors")
            network = resnet18(weights=None)
            network.fc = torch.nn.Linear(network.fc.in_features, 3)
            network.load_state_dict(state, strict=True)
            network.eval()
            network.requires_grad_(False)
            self.network, self.meta = network, meta
        except Exception:
            # No network or version is made visible unless the entire load succeeds.
            self.network, self.meta = None, None
            logger.exception("Trained model unavailable; service is degraded")

    def predict(self, tensor: torch.Tensor) -> list[float]:
        """Called only after availability checking; no random network fallback."""
        if not self.loaded or self.network is None:
            raise RuntimeError("Model not loaded")
        with self._lock, torch.no_grad():
            logits = self.network(tensor)
            if logits.shape != (1, 3) or not torch.isfinite(logits).all():
                raise RuntimeError("Invalid classifier output")
            probabilities = torch.softmax(logits, dim=1)[0]
            return probabilities.tolist()

    def close(self) -> None:
        self.network, self.meta = None, None
