"""Contract/safety tests only: no test network is offered as real inference."""
import base64
import io
import json
from datetime import datetime, timezone

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.contracts import Metadata, Metrics, Prediction, PredictRequest
from app.errors import ServiceError
from app.main import cors_origins, create_app
from app.model import ModelStore, file_sha256, read_metadata
from app.preprocessing import decode_png, prepare_training_image, preprocess
from scripts.prepare_openimages import TARGETS, check_counts, eligible_box, verify_classes
from train import seed_everything, transform


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


def metadata(**kwargs):
    return Metadata(version="test", metrics=Metrics(val_accuracy=.8, test_accuracy=.75),
                    trained_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    contract_version="1", data_hash="a" * 64,
                    checkpoint_sha256="b" * 64, seed=2025, **kwargs)


def test_untrained_service_never_exposes_predictions(tmp_path):
    with TestClient(create_app(tmp_path / "missing.pt", [])) as client:
        assert client.get("/api/health").json() == {
            "status": "degraded", "model_loaded": False,
            "model_version": None, "contract_version": "1"}
        assert client.get("/api/models").json() == {"models": []}
        response = client.post("/api/cnn/predict", json={
            "image": png(Image.new("RGB", (224, 224))),
            "model": "cnn_classifier", "contract_version": "1"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "model_not_loaded"
        assert "probabilities" not in response.json()
        assert client.post("/api/cnn/analyze").status_code == 404


@pytest.mark.parametrize("field,value,status,code", [
    ("model", "other", 404, "unknown_model"),
    ("contract_version", "2", 409, "contract_mismatch"),
    ("image", 123, 400, "invalid_image"),
])
def test_exact_request_contract(tmp_path, field, value, status, code):
    with TestClient(create_app(tmp_path / "missing.pt", [])) as client:
        body = {"image": "", "model": "cnn_classifier", "contract_version": "1"}
        body[field] = value
        response = client.post("/api/cnn/predict", json=body)
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert client.post("/api/cnn/predict", json={**body, "extra": True}).status_code == 400
        assert client.post("/api/cnn/predict", content="{").status_code == 400


@pytest.mark.parametrize("size", [(64, 64), (225, 224), (300, 800)])
def test_api_rejects_unprepared_resolutions(size):
    with pytest.raises(ServiceError, match="valid single-frame PNG"):
        decode_png(png(Image.new("RGB", size)))


@pytest.mark.parametrize("value", ["", "not base64", "data:image/png;base64,AAAA", "AAAA"])
def test_invalid_image(value):
    with pytest.raises(ServiceError) as error:
        decode_png(value)
    assert error.value.code == "invalid_image"


def test_byte_limit_before_decode():
    with pytest.raises(ServiceError) as error:
        decode_png("A" * 7_000_000)
    assert error.value.code == "image_too_large"


def test_png_format_and_channels():
    with pytest.raises(ServiceError):
        decode_png(png(Image.new("L", (224, 224))))
    jpeg = io.BytesIO()
    Image.new("RGB", (224, 224)).save(jpeg, format="JPEG")
    with pytest.raises(ServiceError):
        decode_png(base64.b64encode(jpeg.getvalue()).decode())


def test_white_alpha_and_exact_normalization():
    tensor = preprocess(decode_png(png(Image.new("RGBA", (224, 224), (255, 0, 0, 0)))))
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    expected = torch.tensor([(1-.485)/.229, (1-.456)/.224, (1-.406)/.225])
    torch.testing.assert_close(tensor[0, :, 0, 0], expected)


@pytest.mark.parametrize("size", [(320, 180), (181, 321), (1, 1), (224, 224)])
def test_training_and_wire_pipeline_identical_after_encoding(size):
    rng = np.random.default_rng(7)
    source = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    prepared = prepare_training_image(source)
    assert prepared.size == (224, 224)
    torch.testing.assert_close(transform(source), preprocess(decode_png(png(prepared)))[0], rtol=0, atol=0)


def test_api_does_not_double_crop():
    values = np.zeros((224, 224, 3), dtype=np.uint8)
    values[:, 0] = 255
    tensor = preprocess(decode_png(png(Image.fromarray(values))))
    assert tensor[0, 0, 0, 0] > 2
    assert tensor[0, 0, 0, 1] < -2


def test_checkpoint_missing_or_corrupt_is_fail_closed(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Must not initialize any network before validating artifacts")
    monkeypatch.setattr("app.model.resnet18", forbidden)
    store = ModelStore(tmp_path / "model.pt")
    store.load()
    assert not store.loaded and store.meta is None
    (tmp_path / "model.pt").write_bytes(b"not a checkpoint")
    (tmp_path / "model_meta.json").write_text(metadata().model_dump_json())
    second = ModelStore(tmp_path / "model.pt")
    second.load()
    assert not second.loaded
    with pytest.raises(RuntimeError, match="not loaded"):
        second.predict(torch.zeros(1, 3, 224, 224))


def test_metadata_requires_complete_fields(tmp_path):
    path = tmp_path / "model_meta.json"
    raw = metadata().model_dump(mode="json")
    path.write_text(json.dumps(raw))
    assert read_metadata(path).classes == ("airplane", "car", "rocket")
    del raw["input"]["width"]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Incomplete input"):
        read_metadata(path)
    with pytest.raises(ValidationError):
        Metadata.model_validate({**metadata().model_dump(), "trained_at": datetime(2026, 1, 1)})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -.1, 1.1])
def test_nonfinite_or_invalid_metrics(value):
    with pytest.raises(ValidationError):
        Metrics(val_accuracy=value, test_accuracy=.5)


def prediction():
    return dict(predicted_class="rocket", confidence=.7,
                probabilities={"airplane": .2, "car": .1, "rocket": .7},
                model_version="test", timing={"preprocess_ms": 2., "inference_ms": 3., "total_ms": 5.})


def test_prediction_consistency_and_timing():
    assert Prediction(**prediction()).predicted_class == "rocket"
    for patch in [
        {"confidence": .8}, {"predicted_class": "car"},
        {"probabilities": {"airplane": .2, "car": .2, "rocket": .7}},
        {"timing": {"preprocess_ms": 2., "inference_ms": 3., "total_ms": 4.}},
        {"timing": {"preprocess_ms": float("nan"), "inference_ms": 3., "total_ms": 5.}},
    ]:
        with pytest.raises(ValidationError):
            Prediction(**{**prediction(), **patch})


def test_official_names_are_not_silently_substituted(tmp_path):
    path = tmp_path / "classes.csv"
    path.write_text("/m/0cmf2,Fixed-wing aircraft\n/m/0k4j,Car\n/m/09rvcxw,Rocket\n")
    verify_classes(path)
    assert TARGETS["Rocket"] == "/m/09rvcxw"
    path.write_text(path.read_text().replace("Rocket", "Missile"))
    with pytest.raises(ValueError, match="do not substitute"):
        verify_classes(path)


def test_rocket_training_threshold():
    counts = {f"{split}/{label}": 1 for split in ("train", "validation", "test") for label in ("airplane", "car", "rocket")}
    counts["train/rocket"] = 399
    with pytest.raises(ValueError, match=">=400"):
        check_counts(counts)
    counts["train/rocket"] = 400
    check_counts(counts)


def test_human_verified_box_filters():
    box = dict(Source="xclick", Confidence="1", IsGroupOf="0", IsDepiction="0", IsTruncated="0",
               XMin="0", YMin="0", XMax=".5", YMax=".5")
    assert eligible_box(box) == (0., 0., .5, .5)
    for patch in [{"Source": "machine"}, {"IsGroupOf": "1"}, {"XMax": ".01"}, {"XMax": "nan"}]:
        assert eligible_box({**box, **patch}) is None


def test_seed_reproducibility_and_sha256(tmp_path):
    seed_everything(2025)
    first = torch.rand(3)
    seed_everything(2025)
    torch.testing.assert_close(first, torch.rand(3), rtol=0, atol=0)
    with pytest.raises(ValueError):
        seed_everything(-1)
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    assert file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("origin", ["*", "null", "https://site/path", "https://user:pass@site", "https://*.site"])
def test_explicit_cors_only(origin):
    with pytest.raises(ValueError):
        cors_origins([origin])


def test_cors_preflight(tmp_path):
    with TestClient(create_app(tmp_path / "missing.pt", ["http://localhost:8080"])) as client:
        response = client.options("/api/cnn/predict", headers={"Origin": "http://localhost:8080", "Access-Control-Request-Method": "POST"})
        assert response.headers["access-control-allow-origin"] == "http://localhost:8080"
        assert "access-control-allow-origin" not in client.get("/api/health", headers={"Origin": "https://other.example"}).headers


def test_body_limit_including_streamed_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.MAX_REQUEST_BYTES", 64)
    with TestClient(create_app(tmp_path / "missing.pt", [])) as client:
        response = client.post("/api/cnn/predict", content=iter([b"a" * 40, b"b" * 40]))
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "image_too_large"