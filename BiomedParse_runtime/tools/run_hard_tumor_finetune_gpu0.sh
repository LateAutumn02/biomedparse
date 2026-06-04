#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

LOG="BiomedParse_runtime/train_outputs/tumor_hard_finetune/train_gpu0.log"
PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
SCRIPT="BiomedParse_runtime/tools/train_hard_tumor_finetune.py"
MIN_FREE_MIB="${MIN_FREE_MIB:-10000}"
SLEEP_SEC="${SLEEP_SEC:-60}"

mkdir -p "$(dirname "$LOG")"
echo "[$(date '+%F %T')] waiting for GPU0 with at least ${MIN_FREE_MIB} MiB free" >> "$LOG"

while true; do
  used_total=$(nvidia-smi --id=0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
  used=$(echo "$used_total" | cut -d, -f1 | tr -d ' ')
  total=$(echo "$used_total" | cut -d, -f2 | tr -d ' ')
  free=$((total - used))

  if [ "$free" -ge "$MIN_FREE_MIB" ]; then
    echo "[$(date '+%F %T')] starting hard tumor fine-tune on GPU0, free=${free} MiB" >> "$LOG"
    exec env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$PY" "$SCRIPT" \
      --epochs "${EPOCHS:-1}" \
      --steps-per-epoch "${STEPS_PER_EPOCH:-1000}" \
      --val-steps "${VAL_STEPS:-80}" \
      --hard-ratio "${HARD_RATIO:-0.7}" \
      --image-size "${IMAGE_SIZE:-384}" \
      --max-slices "${MAX_SLICES:-2}" \
      --slice-batch-size "${SLICE_BATCH_SIZE:-1}" \
      --train-mode "${TRAIN_MODE:-adapters_mask}" \
      --amp "${AMP:-bf16}" \
      --log-every "${LOG_EVERY:-20}" \
      >> "$LOG" 2>&1
  fi

  sleep "$SLEEP_SEC"
done
