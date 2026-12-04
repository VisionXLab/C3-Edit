#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python pipeline/prepare_source_masks.py \
  --config "${CONFIG:-configs/config.yaml}" \
  "$@"
