#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

LOG="BiomedParse_runtime/eval_outputs/per_label_survey/prompt_chunked_gpu0.log"
PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
SCRIPT="BiomedParse_runtime/tools/per_label_full_survey.py"
MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"
SLEEP_SEC="${SLEEP_SEC:-60}"
PROMPT_CHUNK_SIZE="${PROMPT_CHUNK_SIZE:-2}"
SLICE_BATCH_SIZE="${SLICE_BATCH_SIZE:-1}"
AMP="${AMP:-}"

mkdir -p "$(dirname "$LOG")"

echo "[$(date '+%F %T')] waiting for GPU0 with at least ${MIN_FREE_MIB} MiB free" >> "$LOG"

while true; do
  used_total=$(nvidia-smi --id=0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
  used=$(echo "$used_total" | cut -d, -f1 | tr -d ' ')
  total=$(echo "$used_total" | cut -d, -f2 | tr -d ' ')
  free=$((total - used))

  if [ "$free" -ge "$MIN_FREE_MIB" ]; then
    echo "[$(date '+%F %T')] starting prompt-chunked retry on GPU0, free=${free} MiB, prompt_chunk_size=${PROMPT_CHUNK_SIZE}" >> "$LOG"
    exec env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$PY" "$SCRIPT" \
      --slice-batch-size "$SLICE_BATCH_SIZE" \
      --prompt-chunk-size "$PROMPT_CHUNK_SIZE" \
      --amp "$AMP"
  fi

  sleep "$SLEEP_SEC"
done
