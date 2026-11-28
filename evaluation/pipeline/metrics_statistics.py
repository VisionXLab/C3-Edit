"""Case-macro statistics; usable after evaluation or independently from CSV."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


LEVELS = {"easy": "Easy", "medium": "Medium", "hard": "Hard", "extreme": "Extreme"}
METRICS = ("ISR", "SIA", "TAP", "PSNR", "SSIM")

LEGACY_COLUMNS = {
    "tap_status": "edit_consistency_status",
    "tap_score": "edit_consistency_score",
    "ntc_status": "nonedit_status",
}


def build_statistics(
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    manifest_path: Path,
    metrics_path: Path,
) -> dict[str, Any]:
    by_id = {int(record["id"]): record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate manifest IDs")
    seen: set[int] = set()
    cases = []
    for row in rows:
        # Normalize historical metrics_v3 CSV headers at the input boundary.
        row = dict(row)
        for current, previous in LEGACY_COLUMNS.items():
            if current not in row and previous in row:
                row[current] = row[previous]
        case_id = int(row["id"])
        if case_id in seen:
            raise ValueError(f"Duplicate CSV ID: {case_id}")
        seen.add(case_id)
        record = by_id[case_id]
        if str(row["mapping_id"]) != str(record["mapping_id"]):
            raise ValueError(f"Mapping ID mismatch: {case_id}")
        level = LEVELS[record["difficulty_level"]]
        values = {}
        if row["instruction_following_status"] == "ok":
            yes = int(row["instruction_following_yes"])
            total = int(row["instruction_following_total"])
            if not (total == len(record["parsed_output"]["edit_plan"]) and
                    total > 0 and 0 <= yes <= total):
                raise ValueError(f"Invalid IF operation counts: {case_id}")
            score = yes / total
            all_pass = str(row["instruction_following_all_pass"]).lower()
            if (not math.isclose(float(row["instruction_following_score"]), score)
                    or all_pass not in {"true", "false"}
                    or (all_pass == "true") != (yes == total)):
                raise ValueError(f"Inconsistent IF result: {case_id}")
            values.update(ISR=score, SIA=float(yes == total))
        if row["tap_status"] == "ok":
            score = float(row["tap_score"])
            if not 1 <= score <= 5:
                raise ValueError(f"Invalid TAP: {case_id}")
            values["TAP"] = score
        if row["ntc_status"] == "ok":
            for metric in ("PSNR", "SSIM"):
                value = float(row[metric.lower()])
                if math.isnan(value) or (not math.isfinite(value) and
                                         not (metric == "PSNR" and value > 0)):
                    raise ValueError(f"Invalid {metric}: {case_id}")
                if metric == "SSIM" and not -1 <= value <= 1:
                    raise ValueError(f"Invalid SSIM: {case_id}")
                values[metric] = value
        cases.append((level, row, values))

    def aggregate(selected: list) -> dict[str, Any]:
        samples = {key: [v[key] for _, _, v in selected if key in v]
                   for key in METRICS}
        infinite_counts = {key: sum(value == math.inf for value in values)
                           for key, values in samples.items()}
        # Preserve per-case values; exclude infinite PSNR only from aggregation.
        samples["PSNR"] = [value for value in samples["PSNR"] if math.isfinite(value)]
        averages = {key: mean(values) if values else None
                    for key, values in samples.items()}
        return {
            "cases": len(selected),
            "means": averages,
            "valid_counts": {key: len(values) for key, values in samples.items()},
            "positive_infinite_counts": infinite_counts,
            "status_counts": dict(Counter(str(row["status"]) for _, row, _ in selected)),
        }

    groups = {level: aggregate([case for case in cases if case[0] == level])
              for level in LEVELS.values()}
    groups["Overall"] = aggregate(cases)
    return {
        "schema_version": 3,
        "manifest": str(manifest_path.resolve()),
        "metrics_csv": str(metrics_path.resolve()),
        "manifest_cases": len(records),
        "evaluated_cases": len(rows),
        "level_mapping": LEVELS,
        "aggregation": "Unweighted arithmetic mean of valid cases; Overall pools cases.",
        "missing_policy": "Failed, disabled and inapplicable branches are excluded, not zero-filled.",
        "units": {"ISR": "fraction", "SIA": "fraction", "TAP": "1-5",
                  "PSNR": "dB", "SSIM": "unitless"},
        "nonfinite_policy": "Positive infinite PSNR is excluded from means and valid_counts, counted in positive_infinite_counts; per-case CSV is unchanged; empty means are null.",
        "tables": {"Instruction Following": ["ISR", "SIA"],
                   "Visual Consistency": {"TAP": ["TAP"], "NTC": ["PSNR", "SSIM"]}},
        "groups": groups,
    }


def save_statistics(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--metrics-csv", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.metrics_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    output = args.output or args.metrics_csv.with_name("metrics_statistics.json")
    save_statistics(output, build_statistics(rows, records, args.manifest, args.metrics_csv))
    print(output)


if __name__ == "__main__":
    main()
