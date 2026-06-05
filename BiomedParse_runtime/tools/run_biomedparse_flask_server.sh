#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-7860}"
DEVICE="${DEVICE:-cuda:0}"
SLICE_BATCH_SIZE="${SLICE_BATCH_SIZE:-1}"
AMP="${AMP:-bf16}"
OUTPUT_DIR="${OUTPUT_DIR:-BiomedParse_runtime/api_outputs}"

exec "$PY" BiomedParse_runtime/tools/biomedparse_flask_server.py \
  --host "$HOST" \
  --port "$PORT" \
  --device "$DEVICE" \
  --slice-batch-size "$SLICE_BATCH_SIZE" \
  --amp "$AMP" \
  --output-dir "$OUTPUT_DIR" \
  "$@"
