# C³-Edit Agent

C³-Edit Agent is a training-free agent for complex instruction-guided image editing. It combines **Multi-Strategy Exploration** (Direct Editing, Instruction Enhancement, Multi-Step Decomposition), **Verifiable Progressive Refinement** (refocusing and monotonic local repair), and **Source-Pixel Anchoring** to improve instruction satisfaction while preserving non-target visual content.

## Installation

Use Python 3.11 and install PyTorch matched to your CUDA environment (tested with `torch==2.11.0` and `torchvision==0.26.0`), then install the package and SAM 2.1:

```bash
cd c3edit-agent
pip install -e .
pip install 'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
```

Download the SAM 2.1 Hiera Large checkpoint into the repository-level `weights/` directory (shared with `evaluation/`):

```bash
mkdir -p ../weights
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o ../weights/sam2.1_hiera_large.pt
```

For the default local backend, download the **Qwen-Image-2.1-Turbo** weights into `../weights/Qwen-Image-2.1-Turbo` (or update `editor.model_path` in your config). Relative paths in the configs are resolved from the config file's directory, so `configs/*.yaml` refer to these locations as `../../weights/...`.

## Backends & Configuration

All editing backends share a unified `BaseEditor` interface under `c3edit_agent/backends/`:

| Config | Backend | Description |
|---|---|---|
| `configs/default.yaml` | `qwen_local` | **Default (paper main setting)**: local `Qwen-Image-2.1-Turbo` (8-step Turbo schedule, BF16, KV cache). Set `editor.devices: [cuda:0]` for 1 GPU or `[cuda:0, cuda:1, cuda:2, cuda:3]` for 4-GPU parallel case execution. |
| `configs/flux_local.yaml` | `flux_local` | Optional local `FLUX.2-klein-9B` backend (`device_map: balanced`, BF16, 4 steps). |
| `configs/api_editor.yaml` | `openai_api` | Optional OpenAI/OpenRouter-compatible image editing API backend (requires `IMAGE_API_KEY`). |

Before running, configure your API endpoint and export the environment variable(s) defined in root `.env.example`:

```bash
export OPENAI_API_KEY="your_api_key_here"
# Only needed when using configs/api_editor.yaml:
export IMAGE_API_KEY="your_image_api_key_here"
```

> **Tip**: Copy a template to `configs/default.local.yaml` (`*.local.yaml` is git-ignored) to store your local endpoint and weight paths. Always use a separate `output_dir` when switching editing backends.

### Key Configuration Fields

| Section | Key Fields | Purpose |
|---|---|---|
| `api` | `endpoint`, `model`, `api_key_env` | OpenAI-compatible multimodal LLM used for planning, verification, and pairwise comparison |
| `editor` | `backend`, `model_path` / `endpoint`, `devices`, `target_pixels` | Image editing backend and GPU pool configuration |
| `sam` | `model_config`, `checkpoint`, `device` | SAM 2.1 model used for repair localization and source-pixel anchoring |
| `workers` / `output_dir` | `workers`, `output_dir` | Concurrent case workers and output directory |
| `roles` | per-role `long_edge`, `temperatures`, `attempts`, `timeout` | Request and retry settings for planner, verifier, and anchor roles |

## Usage

### Batch Inference (C³-Edit Bench or Demo)

`scripts/run_batch.py` natively reads `data/demo/demo.json`, `data/c3_edit_bench.json`, or any custom JSON list of `{"id", "image", "instruction"}` records:

```bash
# Run on the bundled 8-case demo
python scripts/run_batch.py \
  --config configs/default.local.yaml \
  --inputs ../data/demo/demo.json

# Run a subset of the full 1,300-case benchmark
python scripts/run_batch.py \
  --config configs/default.local.yaml \
  --inputs ../data/c3_edit_bench.json \
  --limit 10
```

Optional filters: `--ids 1,3,187` or `--limit N`. Relative image paths are resolved from the input JSON's directory (override with `--image-root`).

Re-running the same command resumes each case from the generations and judgments cached in `<output_dir>/<case_id>/`. Use a new `output_dir` whenever you change the backend, model, or prompts.

### Single-Image Inference

```bash
python scripts/run_single.py \
  --config configs/default.local.yaml \
  --image ../data/demo/images/001_easy.jpg \
  --instruction "Replace the bottom pinkish pearl on the left earring with a fully transparent glass sphere containing a tiny floating gold star." \
  --case-id 1
```

## Output Structure

The default `output_dir` is `outputs/c3edit_agent/` at the repository root.

```text
<output_dir>/
├── edited/                  # Flat final images (001.png, 003.png, ...) ready for evaluation
├── batch_status.json        # Batch completion and timing summary
├── health_summary.json      # Per-case health breakdown
└── <case_id>/
    ├── final.png            # Selected final edited image
    ├── trajectory.json      # Full planning, candidate generation, verification, repair & anchoring log
    └── run_status.json      # Case status and elapsed time
```

## Tests

```bash
python -m unittest discover -s tests -v
```
