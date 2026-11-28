from __future__ import annotations

import math

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def align_edited_image(
    source: np.ndarray,
    edited: np.ndarray,
    *,
    aspect_ratio_tolerance: float,
) -> tuple[np.ndarray, bool]:
    source_height, source_width = source.shape[:2]
    edited_height, edited_width = edited.shape[:2]
    source_ratio = source_width / source_height
    edited_ratio = edited_width / edited_height
    relative_error = abs(source_ratio - edited_ratio) / source_ratio
    if relative_error > aspect_ratio_tolerance:
        raise ValueError(
            "Edited image aspect ratio does not match the source image: "
            f"source={source_width}x{source_height}, "
            f"edited={edited_width}x{edited_height}, "
            f"relative_error={relative_error:.6f}"
        )
    if (source_height, source_width) == (edited_height, edited_width):
        return edited, False
    resized = Image.fromarray(edited).resize(
        (source_width, source_height), Image.Resampling.BICUBIC
    )
    return np.asarray(resized), True


def masked_psnr(
    source: np.ndarray, edited: np.ndarray, non_target_mask: np.ndarray
) -> tuple[float, float]:
    difference = source.astype(np.float32) - edited.astype(np.float32)
    mse = float(np.mean(difference[non_target_mask] ** 2))
    if mse <= 1e-12:
        return float("inf"), mse
    psnr = 10.0 * math.log10((255.0**2) / mse)
    return psnr, mse


def masked_ssim(
    source: np.ndarray, edited: np.ndarray, non_target_mask: np.ndarray
) -> float:
    _, similarity_map = structural_similarity(
        source,
        edited,
        channel_axis=2,
        data_range=255,
        full=True,
    )
    if similarity_map.ndim == 3:
        similarity_map = similarity_map.mean(axis=2)
    return float(np.mean(similarity_map[non_target_mask]))


def compute_non_target_consistency(
    source: np.ndarray,
    edited: np.ndarray,
    non_target_mask: np.ndarray,
) -> dict[str, float | None]:
    if not np.any(non_target_mask):
        return {"mse": None, "psnr": None, "ssim": None}
    psnr, mse = masked_psnr(source, edited, non_target_mask)
    return {
        "mse": mse,
        "psnr": psnr,
        "ssim": masked_ssim(source, edited, non_target_mask),
    }


class MetricComputer:
    """Adapter for callers using the original class-based API."""

    def compute(self, source: np.ndarray, edited: np.ndarray, nonedit_mask: np.ndarray):
        return compute_non_target_consistency(source, edited, nonedit_mask)
