from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def create_spotlight(
    image: np.ndarray,
    allowed_mask: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    """Keep the allowed region unchanged and de-emphasize everything else."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB image, got shape={image.shape}")
    if allowed_mask.shape != image.shape[:2]:
        raise ValueError(
            "Spotlight mask size does not match image: "
            f"mask={allowed_mask.shape}, image={image.shape[:2]}"
        )

    outside_brightness = float(config.get("outside_brightness", 0.4))
    outside_saturation = float(config.get("outside_saturation", 0.3))
    outside_blur_px = float(config.get("outside_blur_px", 0.0))
    feather_px = float(config.get("feather_px", 0.0))
    if outside_brightness < 0 or outside_saturation < 0:
        raise ValueError("Spotlight brightness and saturation must be non-negative")
    if outside_blur_px < 0 or feather_px < 0:
        raise ValueError("Spotlight blur and feather radii must be non-negative")

    original = Image.fromarray(image.astype(np.uint8), mode="RGB")
    outside = ImageEnhance.Color(original).enhance(outside_saturation)
    outside = ImageEnhance.Brightness(outside).enhance(outside_brightness)
    if outside_blur_px > 0:
        outside = outside.filter(ImageFilter.GaussianBlur(outside_blur_px))

    alpha = Image.fromarray(allowed_mask.astype(np.uint8) * 255, mode="L")
    if feather_px > 0:
        alpha = alpha.filter(ImageFilter.GaussianBlur(feather_px))
    return np.asarray(Image.composite(original, outside, alpha))


def save_rgb_atomic(path: str | Path, image: np.ndarray) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            Image.fromarray(image.astype(np.uint8), mode="RGB").save(
                handle, format="PNG"
            )
        os.replace(temporary_name, output)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
