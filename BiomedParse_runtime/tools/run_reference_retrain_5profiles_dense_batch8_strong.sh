#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/media/data2/wujingming/biomedsegfm_challenge"
cd "$WORKSPACE"

GPU="${GPU:-0}"
PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
ROOT="${ROOT:-BiomedParse_runtime/train_outputs/reference_retrain_5profiles_dense_20260617_batch8_strong}"
SCRIPT="BiomedParse_runtime/tools/train_reference_dense_attention_brats.py"
PROFILES=(
  brats_t2w_core
  brats_t1n_core
  brats_t2f_core
  brats_t2f_enhancing
  brats_t1n_enhancing
)

mkdir -p "$ROOT"
for profile in "${PROFILES[@]}"; do
  out="$ROOT/$profile"
  mkdir -p "$out"
  echo "$(date -Is) start dense-strong profile=$profile gpu=$GPU" | tee -a "$ROOT/queue.log"
  set +e
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" "$SCRIPT" \
      --profile "$profile" \
      --output-dir "$out" \
      --device cuda:0 \
      --epochs 3 \
      --steps-per-epoch 250 \
      --batch-size 8 \
      --gradient-accumulation 2 \
      --eval-batch-size 8 \
      --image-size 384 \
      --retrieval-top-k 20 \
      --hidden-dim 512 \
      --attention-heads 8 \
      --reference-grid 8 \
      --train-mode head \
      --lr 5e-5 \
      --decoder-lr 2e-5 \
      --weight-decay 1e-4 \
      --amp bf16 \
      --threshold 0.5 \
      --max-val-cases 48 \
      > "$out/train.log" 2>&1
  status=$?
  if [[ "$status" -ne 0 ]]; then
    echo "$(date -Is) dense-strong profile=$profile failed at batch8/384 status=$status; fallback batch4/320" | tee -a "$ROOT/queue.log"
    CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" "$SCRIPT" \
        --profile "$profile" \
        --output-dir "$out/fallback_b4_320" \
        --device cuda:0 \
        --epochs 3 \
        --steps-per-epoch 250 \
        --batch-size 4 \
        --gradient-accumulation 4 \
        --eval-batch-size 4 \
        --image-size 320 \
        --retrieval-top-k 20 \
        --hidden-dim 512 \
        --attention-heads 8 \
        --reference-grid 8 \
        --train-mode head \
        --lr 5e-5 \
        --decoder-lr 2e-5 \
        --weight-decay 1e-4 \
        --amp bf16 \
        --threshold 0.5 \
        --max-val-cases 48 \
        > "$out/fallback_b4_320/train.log" 2>&1
    status=$?
  fi
  set -e
  echo "$(date -Is) done dense-strong profile=$profile status=$status" | tee -a "$ROOT/queue.log"
done
