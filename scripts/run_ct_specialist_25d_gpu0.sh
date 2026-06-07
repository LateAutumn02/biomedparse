#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
GPU_ID="${GPU_ID:-0}"
TAG="$(date '+%Y%m%d_%H%M%S')"
TRAIN_ROOT="BiomedParse_runtime/train_outputs/ct_specialist_25d_${TAG}"
EVAL_ROOT="BiomedParse_runtime/eval_outputs/ct_specialist_25d_${TAG}"
LOG="${TRAIN_ROOT}/queue.log"
mkdir -p "$TRAIN_ROOT" "$EVAL_ROOT"

run_task() {
  local dataset="$1"
  local name="$2"
  local stride="$3"
  local train_out="${TRAIN_ROOT}/${name}"
  local eval_out="${EVAL_ROOT}/${name}"
  echo "[$(date '+%F %T')] START ${name}" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" \
    scripts/lesion_patch_detector2d.py train \
    --dataset "$dataset" \
    --out-dir "$train_out" \
    --crop-size 192 \
    --context-slices 3 \
    --steps "${STEPS:-6000}" \
    --width 64 \
    --batch-size "${BATCH_SIZE:-14}" \
    --max-train-files 3500 \
    --pos-ratio 0.70 \
    --loss-mode focal_bce_dice \
    --focal-alpha 0.70 \
    --focal-gamma 2.0 \
    --dice-coeff 1.0 \
    --jitter 48 \
    --num-workers 4 \
    --log-every 100 >> "$LOG" 2>&1

  for threshold in 0.55 0.65 0.75 0.85; do
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" \
      scripts/lesion_patch_detector2d.py eval \
      --dataset "$dataset" \
      --checkpoint "${train_out}/best.pt" \
      --out-dir "${eval_out}/threshold_${threshold}" \
      --threshold "$threshold" \
      --stride "$stride" \
      --min-voxels 8 \
      --batch-size 32 >> "$LOG" 2>&1
  done
  echo "[$(date '+%F %T')] DONE ${name}" | tee -a "$LOG"
}

run_task ct_lung ct_lung_25d 64
run_task ct_lnq ct_lnq_25d 64

echo "[$(date '+%F %T')] CT SPECIALIST QUEUE COMPLETE" | tee -a "$LOG"
