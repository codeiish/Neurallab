
import base64
import binascii
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from torchvision import transforms

from app.models.resnet import NeuralLabResNet


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_resnet18_augmented.pth"

CLASSES = ["airplane", "car", "rocket"]
MODEL_ID = "cnn_classifier"
MODEL_VERSION = "1.1.0"
CONTRACT_VERSION = "1"

VAL_ACCURACY = 0.9050387596899225

MAX_IMAGE_BYTES = 5 * 1024 * 1024
IMAGE_SIZE = (224, 224)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = None


# --------------------------------------------------
# Model preprocessing
# Frontend already resizes to 224x224.
# Backend only converts to tensor and normalizes.
# --------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Error response helper
# --------------------------------------------------

def api_error(code: str, message: str, status_code: int):
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message
            }
        }
    )


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    image: str
    model: str
    contract_version: str


# --------------------------------------------------
# Model loading
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if MODEL_PATH.exists():
        try:
            checkpoint = torch.load(
                MODEL_PATH,
                map_location=DEVICE,
                weights_only=True
            )

            if checkpoint.get("classes") != CLASSES:
                raise ValueError("Checkpoint classes do not match API classes")

            if checkpoint.get("model_version") != MODEL_VERSION:
                raise ValueError("Unexpected checkpoint model version")

            loaded_model = NeuralLabResNet(
                num_classes=len(CLASSES),
                pretrained=False
            )

            loaded_model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            loaded_model.to(DEVICE)
            loaded_model.eval()

            model = loaded_model

            print("NeuralLab ResNet18 loaded successfully!")
            print(f"Model version: {MODEL_VERSION}")
            print(f"Device: {DEVICE}")

            if DEVICE.type == "cuda":
                print(f"GPU: {torch.cuda.get_device_name(0)}")

        except Exception as error:
            model = None
            print(f"Model loading failed: {error}")

    else:
        print(f"Checkpoint not found: {MODEL_PATH}")

    yield

    model = None


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="NeuralLab API",
    description="NeuralLab Contract v1 - ResNet18 inference API",
    version="1.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


# --------------------------------------------------
# Validation error handler
# --------------------------------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    return api_error(
        "contract_mismatch",
        "Request does not match NeuralLab API contract v1.",
        422
    )


# --------------------------------------------------
# Root
# --------------------------------------------------

@app.get("/")
async def root():
    return {
        "project": "NeuralLab",
        "status": "running",
        "version": MODEL_VERSION,
        "contract_version": CONTRACT_VERSION
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/api/health")
async def health():
    return {
        "status": "ok" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_version": MODEL_VERSION if model is not None else None,
        "contract_version": CONTRACT_VERSION
    }


# --------------------------------------------------
# Models endpoint
# --------------------------------------------------

@app.get("/api/models")
async def get_models():

    if model is None:
        return {"models": []}

    return {
        "models": [
            {
                "id": MODEL_ID,
                "architecture": "resnet18",
                "version": MODEL_VERSION,
                "classes": CLASSES,
                "input": {
                    "width": 224,
                    "height": 224,
                    "channels": 3,
                    "format": "png",
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                },
                "metrics": {
                    "val_accuracy": VAL_ACCURACY,
                    "test_accuracy": None
                },
                "trained_at": None
            }
        ]
    }


# --------------------------------------------------
# Image decoding
# --------------------------------------------------

def decode_image(encoded_image: str):

    try:
        image_bytes = base64.b64decode(
            encoded_image,
            validate=True
        )

    except (binascii.Error, ValueError):
        raise ValueError("Image must be valid Base64.")

    if len(image_bytes) == 0:
        raise ValueError("Image is empty.")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise OverflowError("Image exceeds the 5 MB limit.")

    try:
        with Image.open(BytesIO(image_bytes)) as source:

            if source.format != "PNG":
                raise ValueError("Only PNG images are supported.")

            if source.size != IMAGE_SIZE:
                raise ValueError(
                    "Image dimensions must be exactly 224x224."
                )

            if source.mode not in ("RGB", "RGBA"):
                raise ValueError(
                    "Image must use RGB or RGBA color format."
                )

            source.load()

            if source.mode == "RGBA":
                background = Image.new(
                    "RGB",
                    source.size,
                    (255, 255, 255)
                )

                background.paste(
                    source,
                    mask=source.getchannel("A")
                )

                image = background

            else:
                image = source.copy()

            return image

    except (UnidentifiedImageError, OSError):
        raise ValueError("Could not decode PNG image.")


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/api/cnn/predict")
async def predict(request: PredictionRequest):

    if request.contract_version != CONTRACT_VERSION:
        return api_error(
            "contract_mismatch",
            "Unsupported contract version.",
            400
        )

    if request.model != MODEL_ID:
        return api_error(
            "unknown_model",
            "Requested model is not available.",
            400
        )

    if model is None:
        return api_error(
            "model_not_loaded",
            "NeuralLab model is not loaded.",
            503
        )

    request_start = time.perf_counter()

    # Decode and preprocess image
    try:
        image = decode_image(request.image)

        input_tensor = transform(image).unsqueeze(0)

        input_tensor = input_tensor.to(DEVICE)

    except OverflowError as error:
        return api_error(
            "image_too_large",
            str(error),
            413
        )

    except ValueError as error:
        return api_error(
            "invalid_image",
            str(error),
            400
        )

    preprocess_ms = (
        time.perf_counter() - request_start
    ) * 1000

    # Actual GPU / CPU inference
    try:
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        inference_start = time.perf_counter()

        with torch.inference_mode():
            outputs = model(input_tensor)
            probabilities_tensor = F.softmax(
                outputs,
                dim=1
            )[0]

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        inference_ms = (
            time.perf_counter() - inference_start
        ) * 1000

        probabilities_values = (
            probabilities_tensor.cpu().tolist()
        )

        probabilities = {
            class_name: round(float(probabilities_values[index]), 8)
            for index, class_name in enumerate(CLASSES)
        }

        predicted_class = max(
            probabilities,
            key=probabilities.get
        )

        confidence = probabilities[predicted_class]

        total_ms = (
            time.perf_counter() - request_start
        ) * 1000

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "model": MODEL_ID,
            "model_version": MODEL_VERSION,
            "contract_version": CONTRACT_VERSION,
            "timing": {
                "preprocess_ms": round(preprocess_ms, 3),
                "inference_ms": round(inference_ms, 3),
                "total_ms": round(total_ms, 3)
            }
        }

    except Exception:
        return api_error(
            "internal",
            "An internal error occurred during model inference.",
            500
        )
