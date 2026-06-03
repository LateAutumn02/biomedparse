#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

LOG="BiomedParse_runtime/eval_outputs/per_label_survey/remaining_background.log"
PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
SCRIPT="BiomedParse_runtime/tools/per_label_full_survey.py"
MIN_FREE_MIB="${MIN_FREE_MIB:-15000}"
SLEEP_SEC="${SLEEP_SEC:-60}"

mkdir -p "$(dirname "$LOG")"

echo "[$(date '+%F %T')] waiting for GPU with at least ${MIN_FREE_MIB} MiB free" >> "$LOG"

while true; do
  while IFS=, read -r index used total; do
    index="${index// /}"
    used="${used// /}"
    total="${total// /}"
    free=$((total - used))
    if [ "$free" -ge "$MIN_FREE_MIB" ]; then
      echo "[$(date '+%F %T')] starting on GPU ${index}, free=${free} MiB" >> "$LOG"
      exec env CUDA_VISIBLE_DEVICES="$index" PYTHONUNBUFFERED=1 "$PY" "$SCRIPT" --slice-batch-size 1
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits)

  sleep "$SLEEP_SEC"
done
