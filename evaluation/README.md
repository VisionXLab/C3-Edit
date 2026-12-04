# C³-Edit Bench Evaluation

Evaluate instruction-guided image edits on **C³-Edit Bench**. The evaluator takes a flat directory of edited images (one image per benchmark case) and reports both instruction following and visual consistency metrics.

| Dimension | Metric | Reported Value |
|---|---|---|
| Instruction Following (IF) | Instruction Satisfaction Rate (ISR) | Mean fraction of atomic checklist items satisfied per task |
| Instruction Following (IF) | Strict Instruction Accuracy (SIA) | Fraction of tasks where every checklist item is satisfied |
| Visual Consistency (VC) | Target Attribute Preservation (TAP) | Mean judge rating (1–5) for preserving non-requested attributes within the target region |
| Visual Consistency (VC) | Non-Target Consistency (NTC) | PSNR (dB) and SSIM over the non-target background region |

Higher is better for all five metrics. `ISR` and `SIA` are stored as fractions (multiply by 100 for percentages).

## Installation

Use a Python environment with PyTorch and torchvision matched to your GPU, then install SAM 2.1 and dependencies:

```bash
cd evaluation
pip install 'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
pip install -r requirements.txt
mkdir -p ../weights
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o ../weights/sam2.1_hiera_large.pt
```

The checkpoint lives in the repository-level `weights/` directory (shared with `c3edit-agent/`); relative paths in `configs/*.yaml` are resolved from the config file's directory.

## Evaluate a Model

1. Place one model's edited images in a flat directory indexed by leading numeric ID (e.g. `001.png`, `003.png`, or `001_easy.jpg`; supports PNG, JPG/JPEG, WEBP, BMP).
2. Copy `configs/demo.yaml` (for the bundled 8-case demo) or `configs/config.yaml` (for the full 1,300-case benchmark) to a `*.local.yaml` file and set your OpenAI-compatible `endpoint` URLs.
3. Export your API key (see root `.env.example`):

```bash
export OPENAI_API_KEY="your_api_key_here"
```

4. Run the evaluator (use a separate output directory per model):

```bash
# Quick check on the bundled 8-case demo
cp configs/demo.yaml configs/demo.local.yaml
CONFIG=configs/demo.local.yaml bash scripts/evaluate.sh \
  /path/to/edited_images /path/to/demo_results

# Full 1,300-case benchmark evaluation
cp configs/config.yaml configs/config.local.yaml
CONFIG=configs/config.local.yaml bash scripts/evaluate.sh \
  /path/to/edited_images /path/to/full_results
```

Re-running the same command reuses cached grounding, mask, and judge results whose inputs (images, prompt, judge settings) are unchanged, and retries cases that previously failed. Pass `--overwrite` to recompute everything.

### Useful Options

Append CLI flags directly to `bash scripts/evaluate.sh`:

- `--ids 1,3,187` or `--limit N` to evaluate a subset.
- `--disable-tap` or `--disable-instruction-following` to run a single branch.
- `--dry-run-judges` to test grounding and mask generation without judge calls.
- `--overwrite` to recompute cached outputs.

## Inputs & Source Masks

- **Benchmark JSON**: Each entry contains `id`, `mapping_id`, `img_path`, `difficulty_level`, `scene_level` (`L1`–`L4`), `final_instruction`, `parsed_output.edit_plan`, `check_question`, `source_mask`, and `force_full_image_mask`.
- **Source Masks**: If `source_masks_dir/manifest.jsonl` is present, the evaluator loads mask paths from it (`mask_path` entries are relative to the manifest's directory); otherwise it automatically resolves each record's `source_mask` field relative to the benchmark JSON directory (or `source_masks_dir`). For custom datasets without precomputed source masks, run `bash scripts/prepare_source_masks.sh`.
- **Full-Image Edits**: `force_full_image_mask: true` marks edits expected to cause image-wide visual effects (e.g., removing a light source changes the global illumination). These tasks bypass localization, evaluate TAP on full native images, and mark NTC inapplicable.

## Outputs

| Output | Contents |
|---|---|
| `metrics.csv` | Per-task IF counts, ISR, SIA flag, `tap_score`, `psnr`, `ssim`, and branch statuses |
| `metrics_statistics.json` | Aggregated means and valid counts across Easy, Medium, Hard, Extreme, and Overall |
| `instruction_following.jsonl`, `tap.jsonl` | Judge responses, evidence, and cache signatures |
| `grounding/`, `edited_masks/`, `allowed_masks/`, `spotlights/` | Intermediate localization and spotlight visualizations |

Recompute summary statistics from an existing `metrics.csv` without API calls:

```bash
python pipeline/metrics_statistics.py \
  --manifest ../data/c3_edit_bench.json \
  --metrics-csv /path/to/results/metrics.csv
```

## Tests

```bash
python -m unittest discover -s tests -v
```
