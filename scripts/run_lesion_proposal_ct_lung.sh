#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
GPU_ID="${GPU_ID:-0}"
OUT_ROOT="${OUT_ROOT:-BiomedParse_runtime/train_outputs/lesion_proposal_ct_lung}"
EVAL_ROOT="${EVAL_ROOT:-BiomedParse_runtime/eval_outputs/lesion_proposal_ct_lung}"
LOG="${OUT_ROOT}/queue.log"
mkdir -p "$OUT_ROOT" "$EVAL_ROOT"

echo "[$(date '+%F %T')] start ct_lung lesion proposal" >> "$LOG"
CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/lesion_proposal_unet2d.py train \
  --dataset ct_lung \
  --out-dir "$OUT_ROOT" \
  --steps "${STEPS:-1200}" \
  --image-size "${IMAGE_SIZE:-256}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --width "${WIDTH:-24}" \
  --max-train-files "${MAX_TRAIN_FILES:-2500}" \
  --pos-ratio "${POS_RATIO:-0.75}" \
  --pos-weight "${POS_WEIGHT:-8.0}" \
  --log-every 50 \
  >> "$LOG" 2>&1
train_rc=$?
echo "[$(date '+%F %T')] train exit=${train_rc}" >> "$LOG"
[ "$train_rc" -ne 0 ] && exit "$train_rc"

for thr in 0.20 0.30 0.40 0.50; do
  CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/lesion_proposal_unet2d.py eval \
    --dataset ct_lung \
    --checkpoint "$OUT_ROOT/best.pt" \
    --out-dir "$EVAL_ROOT/thr_${thr}" \
    --threshold "$thr" \
    --min-voxels "${MIN_VOXELS:-8}" \
    --image-size "${IMAGE_SIZE:-256}" \
    --batch-size 16 \
    >> "$LOG" 2>&1
done
echo "[$(date '+%F %T')] queue finished" >> "$LOG"
