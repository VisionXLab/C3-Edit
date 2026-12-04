"""Run independent cases concurrently and save per-case trajectories plus flat edited outputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c3edit_agent.errors import PendingCase
from c3edit_agent.health import counts as health_counts
from c3edit_agent.runner import load_pipeline
from c3edit_agent.utils import write


def normalize_row(row, image_root=None):
    """Accept both C3-Edit Bench JSON rows and simple {id, image, instruction} rows."""
    case_id = row['id']
    raw_image = row.get('image') or row.get('img_path')
    instruction = row.get('instruction') or row.get('final_instruction')
    if not raw_image:
        raise ValueError(f"Case {case_id} is missing 'image' / 'img_path'")
    if not instruction:
        raise ValueError(f"Case {case_id} is missing 'instruction' / 'final_instruction'")
    img_path = Path(raw_image)
    if not img_path.is_absolute() and image_root is not None:
        img_path = Path(image_root) / img_path
    return {'id': case_id, 'image': str(img_path), 'instruction': instruction}


def export_flat_image(case_id, final_path, output_dir):
    """Copy the final edited image to <output_dir>/edited/<id>.png for direct evaluation."""
    src = Path(final_path)
    if not src.exists():
        return None
    edited_dir = Path(output_dir) / 'edited'
    edited_dir.mkdir(parents=True, exist_ok=True)
    name = f'{case_id:03d}.png' if isinstance(case_id, int) else f'{case_id}.png'
    dst = edited_dir / name
    shutil.copy2(src, dst)
    return str(dst)


def run_case(pipeline, row):
    start = time.monotonic()
    normalized = normalize_row(row)
    status = {'id': normalized['id'], 'started_at': datetime.now(timezone.utc).isoformat()}
    try:
        result = pipeline.run(normalized['image'], normalized['instruction'], normalized['id'])
        exported = export_flat_image(normalized['id'], result, pipeline.config['output_dir'])
        status.update(complete=True, final_path=str(result))
        if exported:
            status['edited_path'] = exported
    except (Exception, PendingCase) as error:
        status.update(complete=False, error_type=type(error).__name__, error=str(error))
    folder = Path(pipeline.config['output_dir']) / str(normalized['id'])
    saved = [p for p in (folder / 'trajectory.json', folder / 'trajectory.pending.json')
             if p.exists()]
    if saved:
        latest = max(saved, key=lambda p: (p.stat().st_mtime_ns, p.name == 'trajectory.json'))
        trace = json.loads(latest.read_text(encoding='utf-8'))
        status.update(
            health=trace.get('health'),
            plan_failed=trace.get('plan_failed', False),
            multi_step_plan_failed=trace.get('multi_step_plan_failed', False),
        )
    status.update(
        elapsed_seconds=time.monotonic() - start,
        finished_at=datetime.now(timezone.utc).isoformat(),
    )
    write(Path(pipeline.config['output_dir']) / str(normalized['id']) / 'run_status.json', status)
    return status


def load_rows(inputs_path, image_root=None, ids=None, limit=None):
    inputs_path = Path(inputs_path).resolve()
    base_dir = Path(image_root).resolve() if image_root else inputs_path.parent
    raw_rows = json.loads(inputs_path.read_text(encoding='utf-8'))
    rows = [normalize_row(r, image_root=base_dir) for r in raw_rows]
    if ids:
        wanted = {item.strip() for item in ids.split(',') if item.strip()}
        rows = [r for r in rows if str(r['id']) in wanted]
    if limit is not None:
        rows = rows[:limit]
    return rows


def main():
    parser = argparse.ArgumentParser(description='Run C3-Edit Agent on a batch of cases.')
    parser.add_argument('--config', default='configs/default.yaml', help='Path to agent YAML config')
    parser.add_argument('--inputs', required=True,
                        help='Path to C3-Edit Bench JSON (or simple [{id, image, instruction}] JSON)')
    parser.add_argument('--image-root', default=None,
                        help='Base directory for resolving relative image paths (defaults to inputs JSON folder)')
    parser.add_argument('--ids', default=None, help='Optional comma-separated case IDs to run')
    parser.add_argument('--limit', type=int, default=None, help='Optional maximum number of cases to run')
    args = parser.parse_args()

    pipeline = load_pipeline(args.config)
    rows = load_rows(args.inputs, image_root=args.image_root, ids=args.ids, limit=args.limit)
    case_ids = [r['id'] for r in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError('Duplicate case IDs')

    pipeline.client.begin_batch()
    start = time.monotonic()
    statuses = []
    with ThreadPoolExecutor(max_workers=pipeline.config['workers']) as pool:
        futures = {pool.submit(run_case, pipeline, r): r['id'] for r in rows}
        for f in as_completed(futures):
            result = f.result()
            statuses.append(result)
            print(json.dumps(result), flush=True)
    pipeline.client.finish_batch()
    summary = health_counts(statuses)
    write(Path(pipeline.config['output_dir']) / 'health_summary.json', summary)
    write(
        Path(pipeline.config['output_dir']) / 'batch_status.json',
        {
            'cases': statuses,
            'elapsed_seconds': time.monotonic() - start,
            'complete': all((r['complete'] for r in statuses)),
            'health_summary': summary,
        },
    )
    print(json.dumps({'health_summary': summary}), flush=True)
    if not all((r['complete'] for r in statuses)):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
