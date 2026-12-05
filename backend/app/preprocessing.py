"""Canonical contract v1 image decoding and deterministic Pillow preprocessing."""
import base64
import binascii
import io
import math
import warnings

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from .contracts import MAX_IMAGE_BYTES
from .errors import ServiceError

MAX_PIXELS = 20_000_000
MAX_SIDE = 16_384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode_png(value: str) -> Image.Image:
    """Strict base64, PNG only, no APNG; limit compressed bytes and pixel memory."""
    if len(value) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ServiceError("image_too_large", "Decoded image exceeds 5 MiB.")
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ServiceError("invalid_image", "Expected base64 PNG without a data prefix.") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise ServiceError("image_too_large", "Decoded image exceeds 5 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            # verify() checks PNG CRCs; a separate open is required after verification.
            with Image.open(io.BytesIO(raw)) as probe:
                if probe.format != "PNG" or getattr(probe, "n_frames", 1) != 1:
                    raise ValueError("Only single-frame PNG is supported")
                if probe.width * probe.height > MAX_PIXELS or max(probe.size) > MAX_SIDE:
                    raise ServiceError("image_too_large", "Image exceeds safe dimension limits.")
                if probe.size != (224, 224) or probe.mode not in ("RGB", "RGBA"):
                    raise ValueError("Contract requires a prepared 224x224 RGB PNG")
                probe.verify()
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                return image.copy()
    except ServiceError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ServiceError("image_too_large", "Image exceeds safe dimension limits.") from exc
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError) as exc:
        raise ServiceError("invalid_image", "Expected a valid single-frame PNG.") from exc


def prepare_training_image(image: Image.Image) -> Image.Image:
    """Match browser geometry: round resize dimensions, floor crop offsets.

    Pillow bilinear is the training reference. Browser canvas rasterizers may
    differ slightly; geometry, white composite and normalization are identical.
    Never run this on already prepared API images (it would crop them twice).
    """
    rgba = image.convert("RGBA")
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    width, height = rgb.size
    scale = 256 / min(width, height)
    size = (math.floor(width * scale + .5), math.floor(height * scale + .5))
    if max(size) > MAX_SIDE or size[0] * size[1] > 40_000_000:
        raise ValueError("Unsafe training image aspect ratio")
    rgb = rgb.resize(size, Image.Resampling.BILINEAR)
    left, top = (size[0] - 224) // 2, (size[1] - 224) // 2
    return rgb.crop((left, top, left + 224, top + 224))


def preprocess(image: Image.Image) -> torch.Tensor:
    """Normalize the prepared 224x224 wire image exactly once; NCHW float32."""
    if image.size != (224, 224) or image.mode not in ("RGB", "RGBA"):
        raise ServiceError("invalid_image", "Expected prepared 224x224 RGB PNG.")
    rgba = image.convert("RGBA")
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    values = np.asarray(rgb, dtype=np.float32) / np.float32(255)
    values = (values - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(values.transpose(2, 0, 1))).unsqueeze(0)
