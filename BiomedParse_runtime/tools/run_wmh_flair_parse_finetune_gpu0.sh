#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
GPU_ID="${GPU_ID:-0}"
TAG="$(date '+%Y%m%d_%H%M%S')"
MANIFEST_ROOT="BiomedParse_runtime/eval_outputs/tumor_f1_research/wmh_flair_parse"
TRAIN_OUT="BiomedParse_runtime/train_outputs/wmh_flair_parse_${TAG}"
EVAL_OUT="BiomedParse_runtime/eval_outputs/tumor_f1_research/wmh_flair_parse_${TAG}"
LOG="${TRAIN_OUT}/queue.log"
mkdir -p "$TRAIN_OUT" "$EVAL_OUT"

"$PY" BiomedParse_runtime/tools/build_wmh_flair_parse_manifests.py | tee -a "$LOG"

echo "[$(date '+%F %T')] train focused BiomedParse adapter" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" \
  BiomedParse_runtime/tools/train_hard_tumor_finetune.py \
  --hard-manifest "${MANIFEST_ROOT}/train_manifest.tsv" \
  --preserve-manifest "${MANIFEST_ROOT}/preserve_manifest.tsv" \
  --output-dir "$TRAIN_OUT" \
  --epochs 1 \
  --steps-per-epoch "${STEPS:-1200}" \
  --val-steps 80 \
  --hard-ratio 1.0 \
  --image-size 320 \
  --max-slices 4 \
  --slice-batch-size 1 \
  --lr 1e-5 \
  --adapter-rank 32 \
  --adapter-scale 0.1 \
  --train-mode adapters_mask \
  --seg-loss-mode pos_bce \
  --seg-pos-weight 2.0 \
  --amp bf16 \
  --log-every 20 >> "$LOG" 2>&1

for threshold in 0.30 0.40 0.50 0.60 0.70; do
  name="threshold_${threshold}"
  echo "[$(date '+%F %T')] evaluate ${name}" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" \
    BiomedParse_runtime/tools/eval_hard_tumor_finetune.py \
    --targets "${MANIFEST_ROOT}/eval_targets.tsv" \
    --finetuned-checkpoint "${TRAIN_OUT}/best.pt" \
    --out-dir "${EVAL_OUT}/${name}" \
    --datasets MR_WMH_FLAIR \
    --max-cases 0 \
    --slice-batch-size 1 \
    --threshold "$threshold" \
    --adapter-rank 32 \
    --adapter-scale 0.1 \
    --train-mode adapters_mask >> "$LOG" 2>&1
done

echo "[$(date '+%F %T')] WMH FLAIR Parse experiment complete" | tee -a "$LOG"
