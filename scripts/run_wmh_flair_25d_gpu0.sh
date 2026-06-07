#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
GPU_ID="${GPU_ID:-0}"
TAG="$(date '+%Y%m%d_%H%M%S')"
TRAIN_OUT="BiomedParse_runtime/train_outputs/wmh_flair_25d_${TAG}"
EVAL_OUT="BiomedParse_runtime/eval_outputs/wmh_flair_25d_${TAG}"
LOG="${TRAIN_OUT}/run.log"
mkdir -p "$TRAIN_OUT" "$EVAL_OUT"

echo "[$(date '+%F %T')] train WMH FLAIR 2.5D" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/lesion_patch_detector2d.py train \
  --dataset mr_wmh_flair \
  --out-dir "$TRAIN_OUT" \
  --crop-size 192 \
  --context-slices 3 \
  --steps "${STEPS:-6000}" \
  --width 64 \
  --batch-size "${BATCH_SIZE:-28}" \
  --max-train-files 0 \
  --pos-ratio 0.70 \
  --loss-mode focal_bce_dice \
  --focal-alpha 0.70 \
  --focal-gamma 2.0 \
  --dice-coeff 1.0 \
  --jitter 48 \
  --num-workers 4 \
  --log-every 100 >> "$LOG" 2>&1
rc=$?
echo "[$(date '+%F %T')] train finished rc=${rc}" | tee -a "$LOG"
if [ "$rc" -ne 0 ]; then
  exit "$rc"
fi

for threshold in 0.45 0.55 0.65 0.75 0.85; do
  for min_voxels in 16 32 64 128; do
    name="thr_${threshold}_min_${min_voxels}"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/lesion_patch_detector2d.py eval \
      --dataset mr_wmh_flair \
      --checkpoint "${TRAIN_OUT}/best.pt" \
      --out-dir "${EVAL_OUT}/${name}" \
      --threshold "$threshold" \
      --stride 64 \
      --min-voxels "$min_voxels" \
      --batch-size 32 >> "$LOG" 2>&1
  done
done

echo "[$(date '+%F %T')] all evaluations finished" | tee -a "$LOG"
