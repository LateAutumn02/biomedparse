#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

LOG="BiomedParse_runtime/eval_outputs/tumor_f1_research/prompt_ensemble_gpu0.log"
PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
SCRIPT="BiomedParse_runtime/tools/tumor_prompt_ensemble_eval.py"
MIN_FREE_MIB="${MIN_FREE_MIB:-15000}"
SLEEP_SEC="${SLEEP_SEC:-60}"
DATASETS="${DATASETS:-CT_AbdTumor}"
MAX_CASES="${MAX_CASES:-6}"
MAX_PROMPTS="${MAX_PROMPTS:-6}"
SLICE_BATCH_SIZE="${SLICE_BATCH_SIZE:-1}"

mkdir -p "$(dirname "$LOG")"
echo "[$(date '+%F %T')] waiting for GPU0 with at least ${MIN_FREE_MIB} MiB free" >> "$LOG"

while true; do
  used_total=$(nvidia-smi --id=0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
  used=$(echo "$used_total" | cut -d, -f1 | tr -d ' ')
  total=$(echo "$used_total" | cut -d, -f2 | tr -d ' ')
  free=$((total - used))

  if [ "$free" -ge "$MIN_FREE_MIB" ]; then
    echo "[$(date '+%F %T')] starting tumor prompt ensemble on GPU0, free=${free} MiB" >> "$LOG"
    exec env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$PY" "$SCRIPT" \
      --cuda-device 0 \
      --datasets "$DATASETS" \
      --max-cases "$MAX_CASES" \
      --max-prompts "$MAX_PROMPTS" \
      --slice-batch-size "$SLICE_BATCH_SIZE" \
      >> "$LOG" 2>&1
  fi

  sleep "$SLEEP_SEC"
done
