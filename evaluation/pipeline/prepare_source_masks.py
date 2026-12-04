from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from grounding import ground_source_image
from masks import SAM2Segmenter
from utils import (
    load_benchmark,
    load_case_set,
    load_config,
    operations_for_record,
    parse_ids,
    read_jsonl,
    read_rgb,
    resolve_path,
    resolve_source_image,
    save_mask,
    select_records,
    write_jsonl_atomic,
)


VALID_SAVE_MODES = {"case", "atomic"}


def asset_save_mode(asset: dict[str, Any]) -> str:
    if asset.get("save_mode") in VALID_SAVE_MODES:
        return str(asset["save_mode"])
    return "atomic" if "operation_idx" in asset else "case"


def asset_is_complete(
    asset: dict[str, Any], root: Path, save_mode: str
) -> bool:
    status = asset.get("status")
    if save_mode == "case":
        # Grounding errors are not final: rerunning retries those cases.
        if status != "ok":
            return False
        mask_path = asset.get("mask_path")
        return bool(mask_path and (root / mask_path).exists())

    if status in {"full_image", "not_present", "not_found"}:
        return True
    if status not in {"found", "ambiguous"}:
        return False
    mask_path = asset.get("mask_path")
    return bool(mask_path and (root / mask_path).exists())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare fixed source-side masks for C³-Edit Bench."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--manifest",
        default=None,
        help="Override benchmark.manifest from the config file.",
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Override benchmark.source_dir from the config file.",
    )
    parser.add_argument(
        "--source-masks-dir",
        default=None,
        help="Override benchmark.source_masks_dir from the config file.",
    )
    parser.add_argument("--ids", default=None)
    parser.add_argument("--case-set", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--mask-save-mode",
        choices=sorted(VALID_SAVE_MODES),
        default=None,
        help="Mask persistence granularity; defaults to mask.save_mode in config.",
    )
    args = parser.parse_args()

    config, root = load_config(args.config)
    save_mode = args.mask_save_mode or str(
        config.get("mask", {}).get("save_mode", "case")
    )
    if save_mode not in VALID_SAVE_MODES:
        raise ValueError(
            f"mask.save_mode must be one of {sorted(VALID_SAVE_MODES)}"
        )
    benchmark_config = config["benchmark"]
    manifest_path = (
        Path(args.manifest).resolve()
        if args.manifest
        else resolve_path(root, benchmark_config["manifest"])
    )
    source_dir = (
        Path(args.source_dir).resolve()
        if args.source_dir
        else resolve_path(root, benchmark_config["source_dir"])
    )
    source_masks_dir = (
        Path(args.source_masks_dir).resolve()
        if args.source_masks_dir
        else resolve_path(root, benchmark_config["source_masks_dir"])
    )
    benchmark_root = manifest_path.parent
    # mask_path entries in manifest.jsonl are relative to source_masks_dir.
    asset_root = source_masks_dir
    source_masks_dir.mkdir(parents=True, exist_ok=True)
    grounding_dir = source_masks_dir / "grounding"
    grounding_dir.mkdir(parents=True, exist_ok=True)
    atomic_dir = source_masks_dir / "atomic"
    if save_mode == "atomic":
        atomic_dir.mkdir(parents=True, exist_ok=True)

    records = load_benchmark(manifest_path, benchmark_root, source_dir)
    if args.ids and args.case_set:
        raise ValueError("Use either --ids or --case-set, not both")
    selected_ids = (
        load_case_set(args.case_set, root)
        if args.case_set
        else parse_ids(args.ids)
    )
    selected = select_records(records, selected_ids, args.limit)
    prompt_path = resolve_path(
        root, config["grounding"]["source_prompt"]
    )
    prompt_template = prompt_path.read_text(encoding="utf-8")

    asset_manifest_path = source_masks_dir / "manifest.jsonl"
    old_assets = read_jsonl(asset_manifest_path)
    old_by_case: dict[int, list[dict[str, Any]]] = {}
    for asset in old_assets:
        old_by_case.setdefault(int(asset["id"]), []).append(asset)

    to_process = []
    reused_case_ids: set[int] = set()
    for record in selected:
        case_id = int(record["id"])
        existing = [
            asset
            for asset in old_by_case.get(case_id, [])
            if asset_save_mode(asset) == save_mode
        ]
        expected_asset_count = (
            1 if save_mode == "case" else int(record["operations_num"])
        )
        if (
            not args.overwrite
            and len(existing) == expected_asset_count
            and all(
                asset_is_complete(asset, asset_root, save_mode)
                for asset in existing
            )
        ):
            reused_case_ids.add(case_id)
        else:
            to_process.append(record)

    groundings: dict[int, dict[str, Any]] = {}

    def ground_record(record: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        case_id = int(record["id"])
        source_path = resolve_source_image(
            record, benchmark_root, source_dir
        )
        result = ground_source_image(
            source_image_path=source_path,
            final_instruction=record["final_instruction"],
            operations=operations_for_record(record),
            prompt_template=prompt_template,
            config=config["grounding"],
            cache_path=grounding_dir / f"{case_id:03d}.json",
            overwrite=args.overwrite,
        )
        return case_id, result

    workers = max(1, int(config["grounding"].get("workers", 1)))
    if to_process:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(ground_record, record): int(record["id"])
                for record in to_process
            }
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="source grounding",
            ):
                case_id = futures[future]
                try:
                    _, result = future.result()
                except Exception as exc:
                    # Record a grounding error for this case; rerunning retries it.
                    print(f"[prepare-source] case {case_id} failed: {exc!r}", flush=True)
                    result = {"call_status": "error", "error": repr(exc)}
                groundings[case_id] = result

    segmenter = SAM2Segmenter(config["sam2"], root)
    new_assets: list[dict[str, Any]] = []
    selected_ids = {int(record["id"]) for record in selected}
    new_assets.extend(
        asset
        for asset in old_assets
        if int(asset["id"]) not in selected_ids
        or asset_save_mode(asset) != save_mode
    )
    for case_id in reused_case_ids:
        new_assets.extend(
            asset
            for asset in old_by_case[case_id]
            if asset_save_mode(asset) == save_mode
        )

    for record in tqdm(to_process, desc="source SAM2 masks"):
        case_id = int(record["id"])
        mapping_id = str(record["mapping_id"])
        image_stem = Path(str(record["img_path"])).stem
        source_path = resolve_source_image(
            record, benchmark_root, source_dir
        )
        source_image = read_rgb(source_path)
        height, width = source_image.shape[:2]
        grounding = groundings[case_id]
        operations = operations_for_record(record)

        if grounding.get("call_status") != "ok":
            if save_mode == "case":
                new_assets.append(
                    {
                        "id": case_id,
                        "mapping_id": mapping_id,
                        "image_stem": image_stem,
                        "save_mode": "case",
                        "status": "grounding_error",
                        "mask_path": "",
                        "source_width": width,
                        "source_height": height,
                        "review_status": "unreviewed",
                        "error": grounding.get("error", ""),
                    }
                )
            else:
                for operation in operations:
                    new_assets.append(
                        {
                            "id": case_id,
                            "mapping_id": mapping_id,
                            "image_stem": image_stem,
                            "save_mode": "atomic",
                            "operation_idx": operation["operation_idx"],
                            "operation_type": operation["operation_type"],
                            "status": "grounding_error",
                            "boxes": [],
                            "mask_path": "",
                            "source_width": width,
                            "source_height": height,
                            "review_status": "unreviewed",
                            "error": grounding.get("error", ""),
                        }
                    )
            continue

        results_by_index = {
            int(result["operation_idx"]): result
            for result in grounding["operation_results"]
        }
        operation_masks = segmenter.segment_operations(
            source_image, grounding["operation_results"]
        )
        if save_mode == "case":
            case_mask = np.zeros((height, width), dtype=bool)
            operation_results = []
            for operation in operations:
                operation_idx = int(operation["operation_idx"])
                result = results_by_index[operation_idx]
                case_mask |= operation_masks[operation_idx]
                operation_results.append(
                    {
                        "operation_idx": operation_idx,
                        "operation_type": operation["operation_type"],
                        "status": result["status"],
                        "boxes": result["boxes"],
                        "reason": result.get("reason", ""),
                        "warnings": result.get("warnings", []),
                    }
                )
            output_mask = source_masks_dir / (
                f"{image_stem}_source_mask.png"
            )
            save_mask(output_mask, case_mask)
            mask_path = str(output_mask.relative_to(asset_root))
            new_assets.append(
                {
                    "id": case_id,
                    "mapping_id": mapping_id,
                    "image_stem": image_stem,
                    "save_mode": "case",
                    "status": "ok",
                    "operation_results": operation_results,
                    "mask_path": mask_path,
                    "source_width": width,
                    "source_height": height,
                    "grounding_model": config["grounding"]["model"],
                    "prompt": str(prompt_path.relative_to(root)),
                    "sam2_model_config": config["sam2"]["model_config"],
                    "sam2_checkpoint": config["sam2"]["checkpoint"],
                    "review_status": "unreviewed",
                }
            )
        else:
            for operation in operations:
                operation_idx = int(operation["operation_idx"])
                result = results_by_index[operation_idx]
                mask_path = ""
                if result["status"] in {"found", "ambiguous"}:
                    output_mask = atomic_dir / (
                        f"{image_stem}_source_op{operation_idx:02d}_mask.png"
                    )
                    save_mask(output_mask, operation_masks[operation_idx])
                    mask_path = str(output_mask.relative_to(asset_root))
                new_assets.append(
                    {
                        "id": case_id,
                        "mapping_id": mapping_id,
                        "image_stem": image_stem,
                        "save_mode": "atomic",
                        "operation_idx": operation_idx,
                        "operation_type": operation["operation_type"],
                        "status": result["status"],
                        "boxes": result["boxes"],
                        "reason": result.get("reason", ""),
                        "mask_path": mask_path,
                        "source_width": width,
                        "source_height": height,
                        "grounding_model": config["grounding"]["model"],
                        "prompt": str(prompt_path.relative_to(root)),
                        "sam2_model_config": config["sam2"]["model_config"],
                        "sam2_checkpoint": config["sam2"]["checkpoint"],
                        "review_status": "unreviewed",
                    }
                )

    new_assets.sort(
        key=lambda item: (
            int(item["id"]),
            asset_save_mode(item),
            int(item.get("operation_idx", 0)),
        )
    )
    write_jsonl_atomic(asset_manifest_path, new_assets)
    status_counts = Counter(asset.get("status") for asset in new_assets)
    print(
        f"[prepare-source] selected={len(selected)} processed={len(to_process)} "
        f"reused={len(reused_case_ids)} save_mode={save_mode}"
    )
    print(f"[prepare-source] statuses={dict(status_counts)}")
    print(f"[prepare-source] manifest={asset_manifest_path}")


if __name__ == "__main__":
    main()
