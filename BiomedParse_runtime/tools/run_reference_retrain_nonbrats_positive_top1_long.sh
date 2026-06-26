#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/media/data2/wujingming/biomedsegfm_challenge"
cd "$WORKSPACE"

GPU="${GPU:-0}"
PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
ROOT="${ROOT:-BiomedParse_runtime/train_outputs/reference_retrain_nonbrats_dense_20260618_positive_top1_long}"
SCRIPT="BiomedParse_runtime/tools/train_reference_dense_attention_brats.py"
PROFILES=(
  pet_autopet_lesion
  mr_isles_dwi_stroke
  ct_lung_lesion
  ct_lymph_node
  mr_wmh_flair
)

mkdir -p "$ROOT"
for profile in "${PROFILES[@]}"; do
  out="$ROOT/$profile"
  mkdir -p "$out"
  echo "$(date -Is) start nonbrats-positive-top1-long profile=$profile gpu=$GPU" | tee -a "$ROOT/queue.log"
  set +e
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" "$SCRIPT" \
      --profile "$profile" \
      --output-dir "$out" \
      --device cuda:0 \
      --epochs 5 \
      --steps-per-epoch 400 \
      --batch-size 8 \
      --gradient-accumulation 2 \
      --eval-batch-size 8 \
      --image-size 320 \
      --retrieval-top-k 1 \
      --hidden-dim 256 \
      --attention-heads 8 \
      --reference-grid 6 \
      --train-mode fusion \
      --lr 2e-4 \
      --decoder-lr 0 \
      --text-loss-weight 0 \
      --wrong-consistency-weight 0 \
      --weight-decay 1e-4 \
      --amp bf16 \
      --threshold 0.5 \
      --max-val-cases 48 \
      > "$out/train.log" 2>&1
  status=$?
  set -e
  echo "$(date -Is) done nonbrats-positive-top1-long profile=$profile status=$status" | tee -a "$ROOT/queue.log"
done
