from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from api_limiter import api_request_slot, provider_request, ProviderCircuitOpen
from utils import write_json_atomic


GROUNDING_SCHEMA = {
    "type": "object",
    "properties": {
        "operation_results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "operation_idx": {"type": "integer"},
                    "status": {
                        "type": "string",
                        "enum": [
                            "found",
                            "full_image",
                            "not_present",
                            "not_found",
                            "ambiguous",
                        ],
                    },
                    "boxes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "box_2d": {
                                    "type": "array",
                                    "items": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "maximum": 1000,
                                    },
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                                "label": {"type": "string"},
                            },
                            "required": ["box_2d", "label"],
                            "additionalProperties": True,
                        },
                    },
                    "reason": {"type": "string"},
                },
                "required": ["operation_idx", "status", "boxes", "reason"],
                "additionalProperties": True,
            },
        }
    },
    "required": ["operation_results"],
    "additionalProperties": True,
}

VALID_STATUSES = {
    "found",
    "full_image",
    "not_present",
    "not_found",
    "ambiguous",
}


def build_prompt(
    template: str,
    *,
    final_instruction: str,
    operations: list[dict[str, Any]],
) -> str:
    prompt = template
    replacements = {
        "{{FINAL_INSTRUCTION}}": final_instruction,
        "{{OPERATIONS_JSON}}": json.dumps(
            operations, ensure_ascii=False, indent=2
        ),
    }
    for placeholder, value in replacements.items():
        if placeholder not in prompt:
            raise ValueError(f"Prompt template is missing {placeholder}")
        prompt = prompt.replace(placeholder, value)
    return prompt


def encode_image_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(suffix)
    if mime is None:
        raise ValueError(f"Unsupported image type: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def image_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_json_object(content: Any) -> dict[str, Any]:
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
        content = "".join(text_parts)
    if not isinstance(content, str):
        raise ValueError("Model response content is not text")
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Grounding response must be a JSON object")
    return parsed


def clamp_box(raw_box: Any) -> list[int] | None:
    if not isinstance(raw_box, list) or len(raw_box) != 4:
        return None
    values: list[int] = []
    for value in raw_box:
        try:
            values.append(max(0, min(1000, int(round(float(value))))))
        except (TypeError, ValueError):
            return None
    ymin, xmin, ymax, xmax = values
    if ymin >= ymax or xmin >= xmax:
        return None
    return [ymin, xmin, ymax, xmax]


def normalize_response(
    payload: dict[str, Any], operations: list[dict[str, Any]]
) -> dict[str, Any]:
    raw_results = payload.get("operation_results", [])
    by_index: dict[int, dict[str, Any]] = {}
    if isinstance(raw_results, list):
        for result in raw_results:
            if not isinstance(result, dict):
                continue
            try:
                operation_idx = int(result.get("operation_idx"))
            except (TypeError, ValueError):
                continue
            by_index[operation_idx] = result

    normalized = []
    for operation in operations:
        operation_idx = int(operation["operation_idx"])
        raw = by_index.get(operation_idx)
        if raw is None:
            normalized.append(
                {
                    "operation_idx": operation_idx,
                    "status": "not_found",
                    "boxes": [],
                    "reason": "Missing operation result in model response.",
                    "warnings": ["missing_operation_result"],
                }
            )
            continue

        status = str(raw.get("status", "")).strip().lower()
        warnings: list[str] = []
        if status not in VALID_STATUSES:
            warnings.append(f"invalid_status:{status}")
            status = "found" if raw.get("boxes") else "not_found"

        boxes = []
        for box_number, raw_item in enumerate(raw.get("boxes", []), 1):
            if not isinstance(raw_item, dict):
                warnings.append(f"box_{box_number}_not_object")
                continue
            box = clamp_box(raw_item.get("box_2d"))
            if box is None:
                warnings.append(f"box_{box_number}_invalid")
                continue
            boxes.append(
                {
                    "box_2d": box,
                    "label": str(raw_item.get("label", "")).strip()
                    or f"operation_{operation_idx}_target",
                }
            )

        if any(
            item["box_2d"] == [0, 0, 1000, 1000]
            for item in boxes
        ):
            status = "full_image"
            boxes = []
        elif status in {"full_image", "not_present", "not_found"}:
            boxes = []
        elif not boxes:
            warnings.append("localized_status_without_valid_boxes")
            status = "not_found"

        normalized.append(
            {
                "operation_idx": operation_idx,
                "status": status,
                "boxes": boxes,
                "reason": str(raw.get("reason", "")).strip(),
                "warnings": warnings,
            }
        )
    return {"operation_results": normalized}


def _http_request(
    *,
    endpoint: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        exc.parsing_stage = "http_response_json"
        raise


def call_gemini(
    *,
    image_paths: list[Path],
    prompt: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    if not image_paths:
        raise ValueError("At least one grounding image is required")
    api_key_env = str(config.get("api_key_env", "GEMINI_API_KEY"))
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key: set {api_key_env}")

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {"url": encode_image_data_url(image_path)},
        }
        for image_path in image_paths
    )
    request_payload: dict[str, Any] = {
        "model": config["model"],
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
    }
    reasoning_effort = config.get("reasoning_effort")
    if reasoning_effort and reasoning_effort != "default":
        request_payload["reasoning_effort"] = reasoning_effort
    if bool(config.get("use_response_format", True)):
        request_payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "c3edit_grounding",
                "schema": GROUNDING_SCHEMA,
            },
        }

    max_retries = int(config.get("max_retries", 2))
    timeout = int(config.get("timeout", 120))
    last_error = ""
    parse_failures = []
    for attempt in range(max_retries + 1):
        try:
            with api_request_slot():
                with provider_request(str(config["endpoint"]), api_key):
                    response = _http_request(
                        endpoint=str(config["endpoint"]),
                        api_key=api_key,
                        payload=request_payload,
                        timeout=timeout,
                    )
            content = response["choices"][0]["message"]["content"]
            return {
                "call_status": "ok",
                "parsed": extract_json_object(content),
            }
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            if isinstance(exc, json.JSONDecodeError):
                parse_failures.append({
                    "attempt": attempt + 1,
                    "stage": getattr(exc, "parsing_stage", "message_content_json"),
                    "error": str(exc),
                    "raw_response": exc.doc,
                })
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail = exc.read().decode("utf-8")[:1000]
                except Exception:
                    detail = ""
                last_error = f"{exc}; {detail}"
            else:
                last_error = str(exc)
            if isinstance(exc, ProviderCircuitOpen):
                break
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 403:
                break
            if attempt < max_retries:
                time.sleep(2**attempt)
    return {"call_status": "api_error", "error": last_error,
            "parse_failures": parse_failures}


def _ground_images(
    *,
    image_paths: list[Path],
    target_image_path: Path,
    image_side: str,
    final_instruction: str,
    operations: list[dict[str, Any]],
    prompt_template: str,
    config: dict[str, Any],
    cache_fields: dict[str, Any],
    cache_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    current_image_sha256 = image_sha256(target_image_path)
    prompt = build_prompt(
        prompt_template,
        final_instruction=final_instruction,
        operations=operations,
    )
    current_prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if cache_path and cache_path.exists() and not overwrite:
        with cache_path.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        if (
            cached.get("call_status") == "ok"
            and cached.get("image_sha256") == current_image_sha256
            and cached.get("prompt_sha256") == current_prompt_sha256
            and cached.get("model") == config["model"]
            and all(
                cached.get(key) == value
                for key, value in cache_fields.items()
            )
        ):
            return cached

    with Image.open(target_image_path) as image:
        width, height = image.size
    response = call_gemini(
        image_paths=image_paths, prompt=prompt, config=config
    )
    if response["call_status"] == "ok":
        result = {
            "call_status": "ok",
            "image_side": image_side,
            "image_path": str(target_image_path),
            "image_sha256": current_image_sha256,
            "prompt_sha256": current_prompt_sha256,
            "image_size": {"width": width, "height": height},
            "model": config["model"],
            **cache_fields,
            **normalize_response(response["parsed"], operations),
        }
    else:
        result = {
            "call_status": response["call_status"],
            "image_side": image_side,
            "image_path": str(target_image_path),
            "image_sha256": current_image_sha256,
            "prompt_sha256": current_prompt_sha256,
            "image_size": {"width": width, "height": height},
            "model": config["model"],
            **cache_fields,
            "operation_results": [],
            "error": response.get("error", ""),
            "parse_failures": response.get("parse_failures", []),
        }
    if cache_path:
        write_json_atomic(cache_path, result)
    return result


def ground_source_image(
    *,
    source_image_path: Path,
    final_instruction: str,
    operations: list[dict[str, Any]],
    prompt_template: str,
    config: dict[str, Any],
    cache_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    return _ground_images(
        image_paths=[source_image_path],
        target_image_path=source_image_path,
        image_side="source",
        final_instruction=final_instruction,
        operations=operations,
        prompt_template=prompt_template,
        config=config,
        cache_fields={},
        cache_path=cache_path,
        overwrite=overwrite,
    )


def ground_edited_image(
    *,
    source_image_path: Path,
    edited_image_path: Path,
    final_instruction: str,
    operations: list[dict[str, Any]],
    prompt_template: str,
    config: dict[str, Any],
    cache_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    source_image_sha256 = image_sha256(source_image_path)
    return _ground_images(
        image_paths=[source_image_path, edited_image_path],
        target_image_path=edited_image_path,
        image_side="edited",
        final_instruction=final_instruction,
        operations=operations,
        prompt_template=prompt_template,
        config=config,
        cache_fields={
            "source_image_path": str(source_image_path),
            "source_image_sha256": source_image_sha256,
        },
        cache_path=cache_path,
        overwrite=overwrite,
    )
