<div align="center">

<h1>
  <img src="assets/icon.png" alt="C3-Edit" height="36" valign="middle" />
  C³-Edit: Rethinking Complex Instruction-Guided Image Editing across Scenes, Constraints, and Compositions
</h1>

[![Paper](https://img.shields.io/badge/arXiv-2612.16893-b31b1b.svg)](https://arxiv.org/abs/2612.16893)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow.svg)](https://huggingface.co/datasets/VisionXLab/C3-Edit)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="C3-Edit Teaser" width="95%" />
</p>

## Overview

**C³-Edit** systematically studies complex instruction-guided image editing along three complementary dimensions: **sCene complexity**, fine-grained **Constraints**, and operation **Composition**. This repository provides:

### 1. C³-Edit Bench & Evaluation (`data/`, `evaluation/`)

1,300 curated tasks across four difficulty tiers (`Easy`, `Medium`, `Hard`, `Extreme`), evaluated with atomic checklist verification for **Instruction Following (ISR, SIA)** and region-decoupled **Visual Consistency (TAP, NTC-PSNR, NTC-SSIM)**.

<p align="center">
  <img src="assets/benchmark_overview.png" alt="C3-Edit Bench Overview" width="95%" />
</p>

### 2. C³-Edit Agent (`c3edit-agent/`)

A training-free framework combining **Multi-Strategy Exploration**, **Verifiable Progressive Refinement**, and **Source-Pixel Anchoring** (defaulting to `Qwen-Image-2.1-Turbo`, with `FLUX.2-klein-9B` and OpenAI-compatible image API backends supported).

<p align="center">
  <img src="assets/agent_framework.png" alt="C3-Edit Agent Framework" width="95%" />
</p>

## Data & Demo Subset

- **Full Benchmark Metadata**: `data/c3_edit_bench.json` (1,300 tasks with instructions, atomic edit plans, and check questions) is included directly in this repository.
- **Bundled 8-Case Demo (`data/demo/`)**: Includes 8 representative tasks (2 per difficulty tier: IDs `1, 3, 187, 189, 659, 693, 1016, 1017`, covering both localized edits with source masks and the full-image edit branch) so you can verify both the evaluation and agent pipelines right after cloning.
- **Full Images & Source Masks**: The full 1,300 source images (`images/`) and source masks (`source_masks/`) are available on [Hugging Face](https://huggingface.co/datasets/VisionXLab/C3-Edit). Download and place them under `data/images/` and `data/source_masks/` for full-benchmark evaluation.

## Quickstart

### 1. Set Up API Keys

Copy `.env.example` and export your OpenAI-compatible multimodal LLM API key:

```bash
cp .env.example .env
export OPENAI_API_KEY="your_api_key_here"
```

Copy the configuration templates to `*.local.yaml` (git-ignored) and set the `endpoint` fields to your OpenAI-compatible endpoint:

```bash
cp evaluation/configs/demo.yaml evaluation/configs/demo.local.yaml
cp c3edit-agent/configs/default.yaml c3edit-agent/configs/default.local.yaml
```

Model weights (SAM 2.1, Qwen-Image-2.1-Turbo, ...) are expected under the repository-level `weights/` directory; see the sub-READMEs for download commands.

### 2. Evaluate Edited Images on C³-Edit Bench

See [evaluation/README.md](evaluation/README.md) for full installation and metric details. Any image editing model can be evaluated by placing its edited images in a flat directory named by leading numeric ID (e.g., `001.png`).

```bash
cd evaluation
CONFIG=configs/demo.local.yaml bash scripts/evaluate.sh \
  /path/to/edited_images /path/to/eval_results
```

### 3. Run C³-Edit Agent on the 8-Case Demo

See [c3edit-agent/README.md](c3edit-agent/README.md) for full installation and weight setup.

```bash
cd c3edit-agent
python scripts/run_batch.py \
  --config configs/default.local.yaml \
  --inputs ../data/demo/demo.json
```

Per-case trajectories are saved under `<output_dir>/<id>/` (default `outputs/c3edit_agent/`), and flat final images (`001.png`, `003.png`, ...) are automatically written to `<output_dir>/edited/` for direct evaluation.

## Repository Structure

| Path | Description |
|---|---|
| `data/c3_edit_bench.json` | Full 1,300-task C³-Edit Bench metadata |
| `data/demo/` | 8-case quickstart subset (`demo.json`, `images/`, `source_masks/`) |
| `evaluation/` | C³-Edit Bench evaluation pipeline (IF, TAP, NTC metrics & SAM 2 localization) |
| `c3edit-agent/` | Training-free C³-Edit Agent (unified `Qwen-Image-2.1-Turbo` / `FLUX.2-klein-9B` / API backends) |
| `assets/` | Paper figures used in documentation |
| `weights/`, `outputs/` | Local model weights and run outputs (git-ignored, created by you) |
| `.env.example` | Environment variable template for OpenAI-compatible API keys |

## Citation

If you find our work useful in your research, please cite:

```bibtex
@misc{zhang2026c3editrethinkingcomplexinstructionguided,
      title={C$^{3}$-Edit: Rethinking Complex Instruction-Guided Image Editing across Scenes, Constraints, and Compositions},
      author={Peiyuan Zhang and Qiuwei Ren and Xueying Li and Yibo Wang and Wenhui Jin and Hongbo Liu and Ningjing Liu and Xiangyu Zhao and Pengfei Chen and Yu Tian and Shaofeng Zhang and Zhihang Zhong and Xue Yang},
      year={2026},
      eprint={2612.16893},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.16893},
}
```

## License

- **Code**: Released under the [Apache 2.0 License](LICENSE).
- **Benchmark Source Images**: Source images referenced by C³-Edit Bench are drawn from public datasets (SA-1B, OpenImages, DOCCI, MS-COCO, Unsplash Lite, OpenGPT-4o, ShareGPT-4o) and remain subject to their respective original licenses.
