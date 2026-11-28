#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/evaluate.sh EDITED_DIR OUTPUT_DIR [OPTIONS]" >&2
  exit 2
fi

EDITED_DIR="$1"
OUTPUT_DIR="$2"
shift 2

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python pipeline/run_pipeline.py \
  "${EDITED_DIR}" \
  "${OUTPUT_DIR}" \
  --config "${CONFIG:-configs/config.yaml}" \
  "$@"
