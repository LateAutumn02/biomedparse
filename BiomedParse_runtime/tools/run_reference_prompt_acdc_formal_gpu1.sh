#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/media/data2/wujingming/biomedsegfm_challenge"
PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
TRAIN="$WORKSPACE/BiomedParse_runtime/tools/train_reference_prompt_ct_lungs.py"
RUN_NAME="${RUN_NAME:-reference_prompt_acdc_formal_5ep_20260610}"
OUTPUT="$WORKSPACE/BiomedParse_runtime/train_outputs/$RUN_NAME"
LOG="$OUTPUT/train.log"
LOCK="$OUTPUT/run.lock"

MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"
MAX_GPU_UTIL="${MAX_GPU_UTIL:-20}"
SLEEP_SEC="${SLEEP_SEC:-60}"

mkdir -p "$OUTPUT"
cd "$WORKSPACE"
exec 9>"$LOCK"
flock -n 9 || {
  echo "Training is already running for $RUN_NAME" >&2
  exit 1
}

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$LOG"
}

while true; do
  IFS=',' read -r free_mib gpu_util < <(
    nvidia-smi --id=1 --query-gpu=memory.free,utilization.gpu \
      --format=csv,noheader,nounits
  )
  free_mib="${free_mib// /}"
  gpu_util="${gpu_util// /}"
  if [[ "$free_mib" =~ ^[0-9]+$ && "$gpu_util" =~ ^[0-9]+$ ]] \
      && (( free_mib >= MIN_FREE_MIB && gpu_util <= MAX_GPU_UTIL )); then
    break
  fi
  log "waiting for GPU1: ${free_mib:-unknown} MiB free, utilization ${gpu_util:-unknown}%"
  sleep "$SLEEP_SEC"
done

COMMON_ARGS=(
  --profile acdc
  --reference-top-k 5
  --reference-visual-weight 0.7
  --reference-dropout 0.2
  --wrong-reference-prob 0.1
  --image-size 256
  --query-slices 3
  --slice-batch-size 1
  --lr 1e-4
  --min-lr 1e-6
  --weight-decay 1e-4
  --gradient-accumulation 4
  --warmup-steps 100
  --reference-consistency-coeff 0.2
  --adapter-rank 16
  --adapter-scale 0.1
  --amp bf16
  --threshold 0.5
  --seed 42
)

log "GPU1 ready; running 4-step preflight"
env CUDA_VISIBLE_DEVICES=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONUNBUFFERED=1 \
  "$PY" "$TRAIN" \
  "${COMMON_ARGS[@]}" \
  --epochs 1 \
  --steps-per-epoch 4 \
  --skip-validation \
  --output-dir "$OUTPUT/preflight" >> "$LOG" 2>&1

log "preflight passed; starting formal 5-epoch training"
env CUDA_VISIBLE_DEVICES=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONUNBUFFERED=1 \
  "$PY" "$TRAIN" \
  "${COMMON_ARGS[@]}" \
  --epochs 5 \
  --steps-per-epoch 500 \
  --max-val-cases 0 \
  --output-dir "$OUTPUT" >> "$LOG" 2>&1

log "formal training completed"
