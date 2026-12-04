from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
from tqdm import tqdm

from api_limiter import configure_global_api_concurrency
from grounding import ground_edited_image
from judges import (
    evaluate_tap,
    evaluate_instruction_following,
)
from masks import (
    SAM2Segmenter,
    dilate_mask,
    resize_mask,
    resolve_asset_path,
    source_mask_from_asset,
)
from metrics import align_edited_image, compute_non_target_consistency
from metrics_statistics import build_statistics, save_statistics
from spotlight import create_spotlight, save_rgb_atomic
from utils import (
    index_images,
    load_benchmark,
    load_case_set,
    load_config,
    operations_for_record,
    parse_ids,
    read_jsonl,
    read_mask,
    read_rgb,
    resolve_path,
    resolve_source_image,
    save_mask,
    select_records,
    write_csv_atomic,
    write_jsonl_atomic,
)


VALID_SAVE_MODES = {"case", "atomic"}


def asset_save_mode(asset: dict[str, Any]) -> str:
    if asset.get("save_mode") in VALID_SAVE_MODES:
        return str(asset["save_mode"])
    return "atomic" if "operation_idx" in asset else "case"


def edited_asset_is_current(
    asset: dict[str, Any] | None,
    grounding: dict[str, Any],
    save_mode: str,
    output_dir: Path,
    sam2_config: dict[str, Any],
) -> bool:
    if asset is None or asset_save_mode(asset) != save_mode:
        return False
    if asset.get("image_sha256") != grounding.get("image_sha256"):
        return False
    if asset.get("source_image_sha256") != grounding.get(
        "source_image_sha256"
    ):
        return False
    if asset.get("prompt_sha256") != grounding.get("prompt_sha256"):
        return False
    if asset.get("sam2_model_config") != sam2_config.get(
        "model_config"
    ):
        return False
    if asset.get("sam2_checkpoint") != sam2_config.get("checkpoint"):
        return False
    if save_mode == "case":
        mask_path = asset.get("mask_path")
        return bool(mask_path and (output_dir / mask_path).exists())

    stored_results = {
        int(result["operation_idx"]): result
        for result in asset.get("operation_results", [])
    }
    for result in grounding["operation_results"]:
        operation_idx = int(result["operation_idx"])
        stored = stored_results.get(operation_idx)
        if stored is None or stored.get("status") != result.get("status"):
            return False
        if result["status"] in {"found", "ambiguous"}:
            mask_path = stored.get("mask_path")
            if not mask_path or not (output_dir / mask_path).exists():
                return False
    return True


def initial_metric_row(
    record: dict[str, Any],
    *,
    tap_enabled: bool,
    instruction_following_enabled: bool,
) -> dict[str, Any]:
    return {
        "id": int(record["id"]),
        "mapping_id": record["mapping_id"],
        "status": "pending",
        "force_full_image_mask": record.get("force_full_image_mask", False),
        "mask_status": "pending",
        "allowed_area_ratio": None,
        "ntc_status": "pending",
        "psnr": None,
        "ssim": None,
        "tap_status": (
            "pending" if tap_enabled else "disabled"
        ),
        "tap_score": None,
        "instruction_following_status": (
            "pending" if instruction_following_enabled else "disabled"
        ),
        "instruction_following_yes": None,
        "instruction_following_total": None,
        "instruction_following_score": None,
        "instruction_following_all_pass": None,
    }


def rows_by_id(path: Path) -> dict[int, dict[str, Any]]:
    return {int(row["id"]): row for row in read_jsonl(path)}


def persist_result_map(
    path: Path, rows: dict[int, dict[str, Any]]
) -> None:
    write_jsonl_atomic(
        path, [rows[case_id] for case_id in sorted(rows)]
    )


def run_parallel_jobs(
    *,
    jobs: list[tuple[int, Callable[[], dict[str, Any]]]],
    workers: int,
    description: str,
    result_path: Path,
    result_map: dict[int, dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    if not jobs:
        return result_map
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(function): case_id
            for case_id, function in jobs
        }
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=description,
        ):
            case_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "id": case_id,
                    "status": "error",
                    "error": repr(exc),
                }
            result_map[case_id] = result
            persist_result_map(result_path, result_map)
    return result_map


def final_pipeline_status(row: dict[str, Any]) -> str:
    mask_ok = row["mask_status"] == "ok"
    ntc_ok = row["ntc_status"] in {
        "ok",
        "no_non_target_region",
    }
    tap_ok = row["tap_status"] in {
        "ok",
        "no_target_region",
        "disabled",
        "dry_run",
    }
    instruction_ok = row["instruction_following_status"] in {
        "ok",
        "disabled",
        "dry_run",
    }
    checks = [mask_ok, ntc_ok, tap_ok, instruction_ok]
    if all(checks):
        return "ok"
    if any(checks):
        return "partial"
    return "failed"




def resolve_source_assets(
    selected: list[dict[str, Any]],
    manifest_path: Path,
    source_masks_dir: Path,
    source_asset_manifest: Path,
) -> list[dict[str, Any]]:
    """Load source masks from manifest.jsonl, falling back to per-record source_mask paths."""
    if source_asset_manifest.exists():
        return read_jsonl(source_asset_manifest)

    localized = [r for r in selected if not r.get("force_full_image_mask", False)]
    if not localized:
        return []

    assets: list[dict[str, Any]] = []
    missing: list[int] = []
    for record in localized:
        raw_mask = record.get("source_mask")
        resolved = None
        if raw_mask:
            candidates = [
                Path(raw_mask) if Path(raw_mask).is_absolute() else manifest_path.parent / raw_mask,
                source_masks_dir / Path(raw_mask).name,
            ]
            for cand in candidates:
                if cand.exists():
                    resolved = cand.resolve()
                    break
        if resolved is None:
            missing.append(int(record["id"]))
        else:
            assets.append(
                {
                    "id": int(record["id"]),
                    "mapping_id": record.get("mapping_id", ""),
                    "save_mode": "case",
                    "status": "ok",
                    "mask_path": str(resolved),
                }
            )
    if missing:
        raise FileNotFoundError(
            f"Prepared source masks are missing for case IDs {missing[:10]}. "
            "Provide source_masks_dir/manifest.jsonl (or matching source_mask files) "
            "or run scripts/prepare_source_masks.sh first."
        )
    return assets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all C³-Edit Bench metrics."
    )
    parser.add_argument("edited_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--ids", default=None)
    parser.add_argument("--case-set", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--grounding-workers", type=int, default=None,
                        help="Override grounding concurrency for this run only.")
    parser.add_argument("--instruction-workers", type=int, default=None,
                        help="Override instruction-following concurrency for this run only.")
    parser.add_argument("--grounding-timeout", type=int, default=None,
                        help="Override grounding request timeout in seconds for this run only.")
    parser.add_argument("--grounding-retries", type=int, default=None,
                        help="Override grounding extra retry count for this run only.")
    parser.add_argument(
        "--mask-save-mode",
        choices=sorted(VALID_SAVE_MODES),
        default=None,
        help="Mask persistence granularity; defaults to mask.save_mode in config.",
    )
    parser.add_argument(
        "--disable-tap",
        action="store_true",
        help="Skip the Target Attribute Preservation judge.",
    )
    parser.add_argument(
        "--disable-instruction-following",
        action="store_true",
        help="Skip the instruction-following judge.",
    )
    parser.add_argument(
        "--dry-run-judges",
        action="store_true",
        help="Build judge inputs without making judge API requests.",
    )
    args = parser.parse_args()
    if args.grounding_timeout is not None and args.grounding_timeout < 1:
        parser.error("--grounding-timeout must be positive")
    if args.grounding_retries is not None and args.grounding_retries < 0:
        parser.error("--grounding-retries cannot be negative")
    for name in ("grounding_workers", "instruction_workers"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    config, root = load_config(args.config)
    if args.grounding_timeout is not None:
        config["grounding"]["timeout"] = args.grounding_timeout
    if args.grounding_retries is not None:
        config["grounding"]["max_retries"] = args.grounding_retries
    if args.grounding_workers is not None:
        config["grounding"]["workers"] = args.grounding_workers
    if args.instruction_workers is not None:
        config.setdefault("judges", {}).setdefault("instruction_following", {})["workers"] = args.instruction_workers
    global_api_concurrency = int(
        config.get("api", {}).get("global_max_concurrency", 16)
    )
    configure_global_api_concurrency(global_api_concurrency)
    save_mode = args.mask_save_mode or str(
        config.get("mask", {}).get("save_mode", "case")
    )
    if save_mode not in VALID_SAVE_MODES:
        raise ValueError(
            f"mask.save_mode must be one of {sorted(VALID_SAVE_MODES)}"
        )

    judges_config = config.get("judges", {})
    tap_config = judges_config.get("tap", {})
    instruction_config = judges_config.get("instruction_following", {})
    tap_enabled = bool(tap_config.get("enabled", True)) and not (
        args.disable_tap
    )
    instruction_enabled = bool(
        instruction_config.get("enabled", True)
    ) and not args.disable_instruction_following
    if (
        instruction_enabled
        and instruction_config.get("protocol", "full_checklist") != "full_checklist"
    ):
        raise ValueError(
            "Only the full_checklist instruction-following protocol is supported"
        )
    print(
        "[pipeline] "
        f"global_api_concurrency={global_api_concurrency} "
        f"grounding_workers={int(config['grounding'].get('workers', 1))} "
        f"instruction_workers={int(instruction_config.get('workers', 1))} "
        f"tap_workers={int(tap_config.get('workers', 1))}"
    )

    benchmark_config = config["benchmark"]
    manifest_path = resolve_path(root, benchmark_config["manifest"])
    source_dir = resolve_path(root, benchmark_config["source_dir"])
    source_masks_dir = resolve_path(
        root, benchmark_config["source_masks_dir"]
    )
    source_asset_manifest = source_masks_dir / "manifest.jsonl"
    records = load_benchmark(manifest_path, root, source_dir)

    if args.ids and args.case_set:
        raise ValueError("Use either --ids or --case-set, not both")
    selected_ids = (
        load_case_set(args.case_set, root)
        if args.case_set
        else parse_ids(args.ids)
    )
    selected = select_records(records, selected_ids, args.limit)
    selected_by_id = {
        int(record["id"]): record for record in selected
    }
    source_assets = resolve_source_assets(
        selected, manifest_path, source_masks_dir, source_asset_manifest
    )

    edited_images = index_images(args.edited_dir)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    grounding_dir = output_dir / "grounding"
    edited_masks_dir = output_dir / "edited_masks"
    allowed_masks_dir = output_dir / "allowed_masks"
    spotlights_dir = output_dir / "spotlights"
    grounding_dir.mkdir(parents=True, exist_ok=True)
    edited_masks_dir.mkdir(parents=True, exist_ok=True)
    allowed_masks_dir.mkdir(parents=True, exist_ok=True)
    if tap_enabled:
        spotlights_dir.mkdir(parents=True, exist_ok=True)

    edited_atomic_masks_dir = edited_masks_dir / "atomic"
    if save_mode == "atomic":
        edited_atomic_masks_dir.mkdir(parents=True, exist_ok=True)

    rows = {
        int(record["id"]): initial_metric_row(
            record,
            tap_enabled=tap_enabled,
            instruction_following_enabled=instruction_enabled,
        )
        for record in selected
    }

    edited_manifest_path = edited_masks_dir / "manifest.jsonl"
    old_edited_assets = read_jsonl(edited_manifest_path)
    old_edited_assets_by_key = {
        (int(asset["id"]), asset_save_mode(asset)): asset
        for asset in old_edited_assets
    }
    selected_case_ids = set(selected_by_id)
    new_edited_assets = [
        asset
        for asset in old_edited_assets
        if int(asset["id"]) not in selected_case_ids
        or asset_save_mode(asset) != save_mode
    ]

    def persist_edited_assets() -> None:
        new_edited_assets.sort(
            key=lambda asset: (
                int(asset["id"]),
                asset_save_mode(asset),
            )
        )
        write_jsonl_atomic(edited_manifest_path, new_edited_assets)

    # source_assets already resolved above
    source_case_assets = {
        int(asset["id"]): asset
        for asset in source_assets
        if asset_save_mode(asset) == "case"
    }
    source_atomic_assets_by_key = {
        (int(asset["id"]), int(asset["operation_idx"])): asset
        for asset in source_assets
        if asset_save_mode(asset) == "atomic"
    }

    instruction_results_path = output_dir / "instruction_following.jsonl"
    instruction_results: dict[int, dict[str, Any]] = {}
    instruction_job_ids: set[int] = set()
    instruction_missing_ids: set[int] = set()
    instruction_executor: ThreadPoolExecutor | None = None
    instruction_future = None
    if instruction_enabled:
        instruction_prompt_path = resolve_path(
            root, instruction_config["prompt"]
        )
        instruction_prompt = instruction_prompt_path.read_text(
            encoding="utf-8"
        )

        def run_instruction_branch() -> tuple[
            dict[int, dict[str, Any]], set[int], set[int]
        ]:
            branch_results = rows_by_id(instruction_results_path)
            missing_ids = selected_case_ids - set(edited_images)
            for case_id in missing_ids:
                branch_results.pop(case_id, None)

            branch_job_ids: set[int] = set()
            instruction_jobs = []
            for record in selected:
                case_id = int(record["id"])
                edited_path = edited_images.get(case_id)
                if edited_path is None:
                    continue
                source_path = resolve_source_image(
                    record, root, source_dir
                )
                cached = branch_results.get(case_id)
                branch_job_ids.add(case_id)
                instruction_jobs.append(
                    (
                        case_id,
                        lambda record=record,
                        source_path=source_path,
                        edited_path=edited_path,
                        cached=cached: evaluate_instruction_following(
                            record=record,
                            source_path=source_path,
                            edited_path=edited_path,
                            prompt_template=instruction_prompt,
                            config=instruction_config,
                            cached=cached,
                            overwrite=args.overwrite,
                            dry_run=args.dry_run_judges,
                        ),
                    )
                )
            branch_results = run_parallel_jobs(
                jobs=instruction_jobs,
                workers=int(instruction_config.get("workers", 1)),
                description="instruction following",
                result_path=instruction_results_path,
                result_map=branch_results,
            )
            persist_result_map(
                instruction_results_path, branch_results
            )
            return branch_results, branch_job_ids, missing_ids

        instruction_executor = ThreadPoolExecutor(max_workers=1)
        instruction_future = instruction_executor.submit(
            run_instruction_branch
        )

    edited_grounding_prompt_path = resolve_path(
        root, config["grounding"]["edited_prompt"]
    )
    edited_grounding_prompt = edited_grounding_prompt_path.read_text(
        encoding="utf-8"
    )
    unavailable: dict[int, str] = {}
    ground_records = []
    for record in selected:
        case_id = int(record["id"])
        if case_id not in edited_images:
            unavailable[case_id] = "missing_edited_image"
            continue
        if record.get("force_full_image_mask", False):
            continue
        if save_mode == "case":
            asset = source_case_assets.get(case_id)
            if asset is None:
                unavailable[case_id] = "missing_source_mask_asset"
                continue
            if asset.get("status") != "ok":
                unavailable[case_id] = "source_mask_not_ready"
                continue
            mask_path = asset.get("mask_path")
            if not mask_path or not resolve_asset_path(
                mask_path, source_masks_dir, root
            ).exists():
                unavailable[case_id] = "source_mask_not_ready"
                continue
        else:
            operations = operations_for_record(record)
            assets = [
                source_atomic_assets_by_key.get(
                    (case_id, int(operation["operation_idx"]))
                )
                for operation in operations
            ]
            if any(asset is None for asset in assets):
                unavailable[case_id] = "missing_source_mask_asset"
                continue
            if any(
                asset.get("status")
                in {"not_found", "grounding_error"}
                for asset in assets
                if asset is not None
            ):
                unavailable[case_id] = "source_mask_not_ready"
                continue
        ground_records.append(record)

    edited_groundings: dict[int, dict[str, Any]] = {}

    def ground_record(
        record: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        case_id = int(record["id"])
        source_path = resolve_source_image(
            record, root, source_dir
        )
        result = ground_edited_image(
            source_image_path=source_path,
            edited_image_path=edited_images[case_id],
            final_instruction=record["final_instruction"],
            operations=operations_for_record(record),
            prompt_template=edited_grounding_prompt,
            config=config["grounding"],
            cache_path=grounding_dir / f"{case_id:03d}.json",
            overwrite=args.overwrite,
        )
        return case_id, result

    grounding_workers = max(
        1, int(config["grounding"].get("workers", 1))
    )
    if ground_records:
        with ThreadPoolExecutor(
            max_workers=grounding_workers
        ) as executor:
            futures = {
                executor.submit(ground_record, record): int(record["id"])
                for record in ground_records
            }
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="edited grounding",
            ):
                case_id = futures[future]
                try:
                    _, result = future.result()
                except Exception as exc:
                    # Record the failure for this case and keep evaluating the others.
                    print(f"[grounding] case {case_id} failed: {exc!r}", flush=True)
                    result = {"call_status": "error", "error": repr(exc)}
                edited_groundings[case_id] = result

    segmenter = SAM2Segmenter(config["sam2"], root)
    aspect_tolerance = float(
        config.get("alignment", {}).get(
            "aspect_ratio_tolerance", 0.01
        )
    )
    dilation_ratio = float(
        config.get("mask", {}).get("dilation_ratio", 0.02)
    )
    spotlight_config = config.get("spotlight", {})
    tap_jobs_data: list[
        tuple[dict[str, Any], Path, Path]
    ] = []

    for record in tqdm(selected, desc="masks and pixel metrics"):
        case_id = int(record["id"])
        row = rows[case_id]
        image_stem = Path(str(record["img_path"])).stem

        def remove_stale_visual_outputs() -> None:
            for path in (
                allowed_masks_dir
                / f"{image_stem}_allowed_mask.png",
                spotlights_dir / f"{image_stem}_source.png",
                spotlights_dir / f"{image_stem}_edited.png",
            ):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

        if case_id in unavailable:
            remove_stale_visual_outputs()
            status = unavailable[case_id]
            row["mask_status"] = status
            row["ntc_status"] = status
            if tap_enabled:
                row["tap_status"] = status
            continue

        if record.get("force_full_image_mask", False):
            # The benchmark annotation takes precedence over all localization caches.
            source_image = read_rgb(resolve_source_image(record, root, source_dir))
            edited_native = read_rgb(edited_images[case_id])
            allowed_mask = np.ones(source_image.shape[:2], dtype=bool)
            save_mask(allowed_masks_dir / f"{image_stem}_allowed_mask.png", allowed_mask)
            row["mask_status"] = "ok"
            row["allowed_area_ratio"] = 1.0
            row["ntc_status"] = "no_non_target_region"
            if tap_enabled:
                # With full-image scope, native image pairs need no pixel alignment.
                source_spotlight_path = spotlights_dir / f"{image_stem}_source.png"
                edited_spotlight_path = spotlights_dir / f"{image_stem}_edited.png"
                save_rgb_atomic(source_spotlight_path, source_image)
                save_rgb_atomic(edited_spotlight_path, edited_native)
                tap_jobs_data.append((record, source_spotlight_path, edited_spotlight_path))
            continue

        grounding = edited_groundings[case_id]
        if grounding.get("call_status") != "ok":
            remove_stale_visual_outputs()
            row["mask_status"] = "edited_grounding_error"
            row["ntc_status"] = "edited_grounding_error"
            if tap_enabled:
                row[
                    "tap_status"
                ] = "edited_grounding_error"
            continue

        source_path = resolve_source_image(record, root, source_dir)
        source_image = read_rgb(source_path)
        edited_native = read_rgb(edited_images[case_id])
        source_height, source_width = source_image.shape[:2]
        edited_height, edited_width = edited_native.shape[:2]
        try:
            edited_aligned, _ = align_edited_image(
                source_image,
                edited_native,
                aspect_ratio_tolerance=aspect_tolerance,
            )
        except ValueError:
            remove_stale_visual_outputs()
            row["mask_status"] = "invalid_aspect_ratio"
            row["ntc_status"] = "invalid_aspect_ratio"
            if tap_enabled:
                row[
                    "tap_status"
                ] = "invalid_aspect_ratio"
            continue

        edited_operation_masks: dict[int, np.ndarray] = {}
        edited_case_mask: np.ndarray | None = None
        old_edited_asset = old_edited_assets_by_key.get(
            (case_id, save_mode)
        )
        reuse_edited_asset = (
            not args.overwrite
            and edited_asset_is_current(
                old_edited_asset,
                grounding,
                save_mode,
                output_dir,
                config["sam2"],
            )
        )

        if save_mode == "case":
            case_mask_path = (
                edited_masks_dir
                / f"{image_stem}_edited_mask.png"
            )
            if reuse_edited_asset:
                assert old_edited_asset is not None
                edited_case_mask = read_mask(
                    output_dir / old_edited_asset["mask_path"],
                    edited_height,
                    edited_width,
                )
                edited_asset = old_edited_asset
            else:
                generated = segmenter.segment_operations(
                    edited_native, grounding["operation_results"]
                )
                edited_case_mask = np.zeros(
                    (edited_height, edited_width), dtype=bool
                )
                for result in grounding["operation_results"]:
                    operation_idx = int(result["operation_idx"])
                    edited_case_mask |= generated[operation_idx]
                save_mask(case_mask_path, edited_case_mask)
                edited_asset = {
                    "id": case_id,
                    "mapping_id": record["mapping_id"],
                    "image_stem": image_stem,
                    "save_mode": "case",
                    "image_sha256": grounding["image_sha256"],
                    "source_image_sha256": grounding[
                        "source_image_sha256"
                    ],
                    "prompt_sha256": grounding["prompt_sha256"],
                    "sam2_model_config": config["sam2"][
                        "model_config"
                    ],
                    "sam2_checkpoint": config["sam2"][
                        "checkpoint"
                    ],
                    "mask_path": str(
                        case_mask_path.relative_to(output_dir)
                    ),
                }
        else:
            if reuse_edited_asset:
                assert old_edited_asset is not None
                stored_results = {
                    int(result["operation_idx"]): result
                    for result in old_edited_asset[
                        "operation_results"
                    ]
                }
                for result in grounding["operation_results"]:
                    operation_idx = int(result["operation_idx"])
                    stored = stored_results[operation_idx]
                    if result["status"] in {"found", "ambiguous"}:
                        edited_operation_masks[
                            operation_idx
                        ] = read_mask(
                            output_dir / stored["mask_path"],
                            edited_height,
                            edited_width,
                        )
                    elif result["status"] == "full_image":
                        edited_operation_masks[
                            operation_idx
                        ] = np.ones(
                            (edited_height, edited_width), dtype=bool
                        )
                    else:
                        edited_operation_masks[
                            operation_idx
                        ] = np.zeros(
                            (edited_height, edited_width), dtype=bool
                        )
                edited_asset = old_edited_asset
            else:
                generated = segmenter.segment_operations(
                    edited_native, grounding["operation_results"]
                )
                stored_results = []
                for result in grounding["operation_results"]:
                    operation_idx = int(result["operation_idx"])
                    mask = generated[operation_idx]
                    edited_operation_masks[operation_idx] = mask
                    mask_path = ""
                    if result["status"] in {"found", "ambiguous"}:
                        output_mask = edited_atomic_masks_dir / (
                            f"{image_stem}_edited_op"
                            f"{operation_idx:02d}_mask.png"
                        )
                        save_mask(output_mask, mask)
                        mask_path = str(
                            output_mask.relative_to(output_dir)
                        )
                    stored_results.append(
                        {
                            "operation_idx": operation_idx,
                            "status": result["status"],
                            "mask_path": mask_path,
                        }
                    )
                edited_asset = {
                    "id": case_id,
                    "mapping_id": record["mapping_id"],
                    "image_stem": image_stem,
                    "save_mode": "atomic",
                    "image_sha256": grounding["image_sha256"],
                    "source_image_sha256": grounding[
                        "source_image_sha256"
                    ],
                    "prompt_sha256": grounding["prompt_sha256"],
                    "sam2_model_config": config["sam2"][
                        "model_config"
                    ],
                    "sam2_checkpoint": config["sam2"][
                        "checkpoint"
                    ],
                    "operation_results": stored_results,
                }

        new_edited_assets.append(edited_asset)
        persist_edited_assets()

        allowed_mask = np.zeros(
            (source_height, source_width), dtype=bool
        )
        source_problem = False
        if save_mode == "case":
            source_asset = source_case_assets[case_id]
            try:
                source_mask = source_mask_from_asset(
                    source_asset,
                    root=root,
                    masks_dir=source_masks_dir,
                    height=source_height,
                    width=source_width,
                )
            except (FileNotFoundError, ValueError):
                source_problem = True
            if not source_problem:
                if edited_case_mask is None:
                    raise RuntimeError(
                        "Edited case mask was not generated"
                    )
                edited_mask = resize_mask(
                    edited_case_mask,
                    source_height,
                    source_width,
                )
                allowed_mask |= source_mask | edited_mask
        else:
            for operation in operations_for_record(record):
                operation_idx = int(operation["operation_idx"])
                source_asset = source_atomic_assets_by_key[
                    (case_id, operation_idx)
                ]
                try:
                    source_mask = source_mask_from_asset(
                        source_asset,
                        root=root,
                        masks_dir=source_masks_dir,
                        height=source_height,
                        width=source_width,
                    )
                except (FileNotFoundError, ValueError):
                    source_problem = True
                    break
                edited_mask = resize_mask(
                    edited_operation_masks[operation_idx],
                    source_height,
                    source_width,
                )
                allowed_mask |= source_mask | edited_mask

        if source_problem:
            remove_stale_visual_outputs()
            row["mask_status"] = "source_mask_not_ready"
            row["ntc_status"] = "source_mask_not_ready"
            if tap_enabled:
                row[
                    "tap_status"
                ] = "source_mask_not_ready"
            continue

        allowed_mask, _ = dilate_mask(
            allowed_mask, dilation_ratio
        )
        allowed_mask_path = (
            allowed_masks_dir
            / f"{image_stem}_allowed_mask.png"
        )
        save_mask(allowed_mask_path, allowed_mask)
        row["mask_status"] = "ok"
        row["allowed_area_ratio"] = float(allowed_mask.mean())

        non_target_mask = ~allowed_mask
        if np.any(non_target_mask):
            metric_values = compute_non_target_consistency(
                source_image, edited_aligned, non_target_mask
            )
            row["ntc_status"] = "ok"
            row["psnr"] = metric_values["psnr"]
            row["ssim"] = metric_values["ssim"]
        else:
            row["ntc_status"] = "no_non_target_region"

        if tap_enabled:
            if not np.any(allowed_mask):
                for path in (
                    spotlights_dir / f"{image_stem}_source.png",
                    spotlights_dir / f"{image_stem}_edited.png",
                ):
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                row["tap_status"] = "no_target_region"
            else:
                source_spotlight_path = (
                    spotlights_dir / f"{image_stem}_source.png"
                )
                edited_spotlight_path = (
                    spotlights_dir / f"{image_stem}_edited.png"
                )
                save_rgb_atomic(
                    source_spotlight_path,
                    create_spotlight(
                        source_image,
                        allowed_mask,
                        spotlight_config,
                    ),
                )
                save_rgb_atomic(
                    edited_spotlight_path,
                    create_spotlight(
                        edited_aligned,
                        allowed_mask,
                        spotlight_config,
                    ),
                )
                tap_jobs_data.append(
                    (
                        record,
                        source_spotlight_path,
                        edited_spotlight_path,
                    )
                )

    tap_results_path = output_dir / "tap.jsonl"
    tap_results = rows_by_id(tap_results_path)
    tap_job_ids: set[int] = set()
    if tap_enabled:
        tap_prompt_path = resolve_path(root, tap_config["prompt"])
        tap_prompt = tap_prompt_path.read_text(encoding="utf-8")
        tap_jobs = []
        for (
            record,
            source_spotlight_path,
            edited_spotlight_path,
        ) in tap_jobs_data:
            case_id = int(record["id"])
            cached = tap_results.get(case_id)
            tap_job_ids.add(case_id)
            tap_jobs.append(
                (
                    case_id,
                    lambda record=record,
                    source_spotlight_path=source_spotlight_path,
                    edited_spotlight_path=edited_spotlight_path,
                    cached=cached: evaluate_tap(
                        record=record,
                        source_spotlight_path=source_spotlight_path,
                        edited_spotlight_path=edited_spotlight_path,
                        prompt_template=tap_prompt,
                        config=tap_config,
                        cached=cached,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run_judges,
                    ),
                )
            )
        for case_id in selected_case_ids - tap_job_ids:
            tap_results.pop(case_id, None)
        tap_results = run_parallel_jobs(
            jobs=tap_jobs,
            workers=int(tap_config.get("workers", 1)),
            description="Target Attribute Preservation",
            result_path=tap_results_path,
            result_map=tap_results,
        )
        persist_result_map(tap_results_path, tap_results)

    if instruction_future is not None:
        try:
            (
                instruction_results,
                instruction_job_ids,
                instruction_missing_ids,
            ) = instruction_future.result()
        finally:
            assert instruction_executor is not None
            instruction_executor.shutdown(wait=True)
    for case_id in instruction_missing_ids:
        rows[case_id][
            "instruction_following_status"
        ] = "missing_edited_image"

    for case_id, row in rows.items():
        instruction_result = instruction_results.get(case_id)
        if (
            instruction_enabled
            and case_id in instruction_job_ids
            and instruction_result is not None
        ):
            row["instruction_following_status"] = (
                instruction_result.get("status", "error")
            )
            row["instruction_following_yes"] = (
                instruction_result.get("yes_count")
            )
            row["instruction_following_total"] = (
                instruction_result.get("total_count")
            )
            row["instruction_following_score"] = (
                instruction_result.get("score")
            )
            row["instruction_following_all_pass"] = (
                instruction_result.get("all_pass")
            )

        tap_result = tap_results.get(case_id)
        if (
            tap_enabled
            and case_id in tap_job_ids
            and tap_result is not None
        ):
            row["tap_status"] = tap_result.get(
                "status", "error"
            )
            row["tap_score"] = tap_result.get("score")

        row["status"] = final_pipeline_status(row)

    ordered_rows = [rows[case_id] for case_id in sorted(rows)]
    metrics_path = output_dir / "metrics.csv"
    write_csv_atomic(metrics_path, ordered_rows)
    statistics_path = output_dir / "metrics_statistics.json"
    save_statistics(
        statistics_path,
        build_statistics(ordered_rows, records, manifest_path, metrics_path),
    )
    print(f"[statistics] output={statistics_path}")
    status_counts: dict[str, int] = {}
    for row in ordered_rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    print(
        f"[metrics] cases={len(ordered_rows)} "
        f"statuses={status_counts} save_mode={save_mode}"
    )
    print(f"[metrics] output={metrics_path}")


if __name__ == "__main__":
    main()
