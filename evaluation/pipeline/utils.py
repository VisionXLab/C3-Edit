from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML object: {config_path}")
    return config, config_path.parent


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def resolve_judge_prompt(root: Path, value: str | Path) -> Path:
    path = resolve_path(root, value)
    bundled = Path(__file__).resolve().parents[1] / "prompts"
    if not path.exists() and path.resolve().parent == bundled:
        former_names = {
            "instruction_following_v3_prompt.md": "instruction_following_prompt.md",
            "edit_consistency_prompt.md": "target_attribute_preservation_prompt.md",
        }
        return bundled / former_names.get(path.name, path.name)
    return path


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json_atomic(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_name, output)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    input_path = Path(path)
    if not input_path.exists():
        return []
    rows = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {input_path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"JSONL row must be an object at {input_path}:{line_number}"
                )
            rows.append(row)
    return rows


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False))
                handle.write("\n")
        os.replace(temporary_name, output)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_csv_atomic(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, output)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def load_benchmark(
    manifest_path: Path, root: Path, source_dir: Path
) -> list[dict[str, Any]]:
    records = load_json(manifest_path)
    if not isinstance(records, list):
        raise ValueError(f"Benchmark manifest must contain a list: {manifest_path}")

    ids: set[int] = set()
    mapping_ids: set[str] = set()
    errors: list[str] = []
    for position, record in enumerate(records, 1):
        if not isinstance(record, dict):
            errors.append(f"record {position}: not an object")
            continue
        try:
            case_id = int(record["id"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"record {position}: invalid id")
            continue
        if "force_full_image_mask" in record and type(record["force_full_image_mask"]) is not bool:
            errors.append(f"id {case_id}: force_full_image_mask must be a JSON boolean")
        mapping_id = str(record.get("mapping_id", "")).strip()
        if case_id in ids:
            errors.append(f"record {position}: duplicate id {case_id}")
        ids.add(case_id)
        if not mapping_id:
            errors.append(f"record {position}: missing mapping_id")
        elif mapping_id in mapping_ids:
            errors.append(f"record {position}: duplicate mapping_id {mapping_id}")
        mapping_ids.add(mapping_id)

        plan = record.get("parsed_output", {}).get("edit_plan", [])
        if not isinstance(plan, list):
            errors.append(f"id {case_id}: parsed_output.edit_plan is not a list")
            continue
        if int(record.get("operations_num", -1)) != len(plan):
            errors.append(
                f"id {case_id}: operations_num={record.get('operations_num')} "
                f"but edit_plan has {len(plan)} items"
            )

        image_path = resolve_source_image(record, root, source_dir)
        if not image_path.exists():
            errors.append(f"id {case_id}: missing source image {image_path}")

    if errors:
        preview = "\n".join(f"- {item}" for item in errors[:20])
        suffix = "" if len(errors) <= 20 else f"\n... and {len(errors) - 20} more"
        raise ValueError(f"Benchmark validation failed:\n{preview}{suffix}")
    return sorted(records, key=lambda item: int(item["id"]))


def resolve_source_image(
    record: dict[str, Any], root: Path, source_dir: Path
) -> Path:
    img_path = Path(str(record["img_path"]))
    direct = root / img_path
    if direct.exists():
        return direct
    return source_dir / img_path.name


def operations_for_record(record: dict[str, Any]) -> list[dict[str, Any]]:
    plan = record["parsed_output"]["edit_plan"]
    return [
        {
            "operation_idx": index,
            "operation_type": operation["operation_type"],
            "atomic_instruction": operation["atomic_instruction"],
        }
        for index, operation in enumerate(plan, 1)
    ]


def index_images(directory: str | Path) -> dict[int, Path]:
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"Edited image directory does not exist: {folder}")
    result: dict[int, Path] = {}
    duplicates: dict[int, list[Path]] = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        prefix = path.stem.split("_", 1)[0]
        if not prefix.isdigit():
            continue
        case_id = int(prefix)
        if case_id in result:
            duplicates.setdefault(case_id, [result[case_id]]).append(path)
        else:
            result[case_id] = path
    if duplicates:
        details = "; ".join(
            f"{case_id}: {[p.name for p in paths]}"
            for case_id, paths in sorted(duplicates.items())
        )
        raise ValueError(f"Multiple edited images found for the same id: {details}")
    return result


def read_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def read_mask(path: str | Path, height: int, width: int) -> np.ndarray:
    with Image.open(path) as image:
        mask = image.convert("L")
        if mask.size != (width, height):
            mask = mask.resize((width, height), Image.Resampling.NEAREST)
        return np.asarray(mask) > 127


def save_mask(path: str | Path, mask: np.ndarray) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(output)


def select_records(
    records: list[dict[str, Any]], ids: set[int] | None, limit: int | None
) -> list[dict[str, Any]]:
    selected = records
    if ids is not None:
        selected = [record for record in selected if int(record["id"]) in ids]
        missing = ids - {int(record["id"]) for record in selected}
        if missing:
            raise ValueError(f"Unknown benchmark ids: {sorted(missing)}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        selected = selected[:limit]
    return selected


def parse_ids(value: str | None) -> set[int] | None:
    if not value:
        return None
    try:
        return {int(item.strip()) for item in value.split(",") if item.strip()}
    except ValueError as exc:
        raise ValueError("--ids must be a comma-separated list of integers") from exc


def load_case_set(
    case_set_path: str | None, root: Path
) -> set[int] | None:
    if not case_set_path:
        return None
    path = resolve_path(root, case_set_path)
    payload = load_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("ids"), list):
        raise ValueError(f"Case set must contain an ids list: {path}")
    try:
        ids = {int(value) for value in payload["ids"]}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Case set contains a non-integer id: {path}") from exc
    if len(ids) != len(payload["ids"]):
        raise ValueError(f"Case set contains duplicate ids: {path}")
    return ids
