from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils import read_mask


def normalized_box_to_pixels(
    box: list[int], width: int, height: int
) -> list[int] | None:
    ymin, xmin, ymax, xmax = box
    x1 = int(round(xmin * width / 1000.0))
    y1 = int(round(ymin * height / 1000.0))
    x2 = int(round(xmax * width / 1000.0))
    y2 = int(round(ymax * height / 1000.0))
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


def resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask.astype(bool)
    return cv2.resize(
        mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def dilate_mask(mask: np.ndarray, ratio: float) -> tuple[np.ndarray, int]:
    if ratio < 0:
        raise ValueError("Mask dilation ratio cannot be negative")
    radius = int(round(min(mask.shape) * ratio))
    if radius <= 0:
        return mask.astype(bool), 0
    kernel_size = radius * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return dilated.astype(bool), radius


class SAM2Segmenter:
    def __init__(self, config: dict[str, Any], root: Path):
        self.model_config = str(config["model_config"])
        checkpoint = Path(str(config["checkpoint"]))
        self.checkpoint = checkpoint if checkpoint.is_absolute() else root / checkpoint
        self.device = str(config.get("device", "cuda"))
        self._predictor = None

    def _load(self):
        if self._predictor is not None:
            return self._predictor
        if not self.checkpoint.exists():
            raise FileNotFoundError(
                "SAM2 checkpoint not found: "
                f"{self.checkpoint}. Download the configured SAM2.1 checkpoint first."
            )

        import torch

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"SAM2 is configured for {self.device}, but CUDA is unavailable."
            )
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(
            self.model_config,
            str(self.checkpoint),
            device=self.device,
            mode="eval",
        )
        self._predictor = SAM2ImagePredictor(model)
        return self._predictor

    def segment_operations(
        self,
        image: np.ndarray,
        operation_results: list[dict[str, Any]],
    ) -> dict[int, np.ndarray]:
        height, width = image.shape[:2]
        output: dict[int, np.ndarray] = {}
        localized = [
            result
            for result in operation_results
            if result["status"] in {"found", "ambiguous"} and result.get("boxes")
        ]

        if localized:
            predictor = self._load()
            import torch

            inference_context = torch.inference_mode()
            autocast_context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device.startswith("cuda")
                else nullcontext()
            )
            with inference_context, autocast_context:
                predictor.set_image(image)
                for result in localized:
                    pixel_boxes = []
                    for box in result["boxes"]:
                        pixel = normalized_box_to_pixels(
                            box["box_2d"], width, height
                        )
                        if pixel is not None:
                            pixel_boxes.append(pixel)
                    if not pixel_boxes:
                        output[int(result["operation_idx"])] = np.zeros(
                            (height, width), dtype=bool
                        )
                        continue
                    masks, _, _ = predictor.predict(
                        box=np.asarray(pixel_boxes, dtype=np.float32),
                        multimask_output=False,
                    )
                    masks = np.asarray(masks)
                    if masks.ndim == 3:
                        # One box: [1, H, W].
                        masks = masks[:, None, :, :]
                    if masks.ndim != 4:
                        raise RuntimeError(
                            f"Unexpected SAM2 mask shape: {masks.shape}"
                        )
                    output[int(result["operation_idx"])] = np.any(
                        masks[:, 0] > 0, axis=0
                    )

        for result in operation_results:
            operation_idx = int(result["operation_idx"])
            if operation_idx in output:
                continue
            if result["status"] == "full_image":
                output[operation_idx] = np.ones((height, width), dtype=bool)
            else:
                output[operation_idx] = np.zeros((height, width), dtype=bool)
        return output


def resolve_asset_path(
    mask_path: str | Path, masks_dir: Path, root: Path
) -> Path:
    """Resolve a source-mask path from manifest.jsonl.

    Relative paths are resolved against the directory containing
    manifest.jsonl (``masks_dir``); paths relative to the config directory
    (``root``) are also accepted.
    """
    path = Path(mask_path)
    if path.is_absolute():
        return path
    for candidate in (masks_dir / path, root / path):
        if candidate.exists():
            return candidate
    return masks_dir / path


def source_mask_from_asset(
    asset: dict[str, Any],
    *,
    root: Path,
    masks_dir: Path,
    height: int,
    width: int,
) -> np.ndarray:
    status = asset["status"]
    if status == "full_image":
        return np.ones((height, width), dtype=bool)
    if status in {"not_present", "not_found"}:
        return np.zeros((height, width), dtype=bool)
    mask_path = asset.get("mask_path")
    if not mask_path:
        raise ValueError(
            "Localized source asset is missing mask_path: "
            f"id={asset.get('id')} op={asset.get('operation_idx')}"
        )
    return read_mask(
        resolve_asset_path(mask_path, masks_dir, root), height, width
    )
