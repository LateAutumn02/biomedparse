#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/media/data2/wujingming/biomedsegfm_challenge"
cd "$WORKSPACE"

GPU="${GPU:-1}"
PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
ROOT="${ROOT:-BiomedParse_runtime/train_outputs/reference_retrain_5profiles_input_20260617_batch4_head}"
SCRIPT="BiomedParse_runtime/tools/train_reference_input_fusion_brats.py"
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
  echo "$(date -Is) start input profile=$profile gpu=$GPU" | tee -a "$ROOT/queue.log"
  set +e
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" "$SCRIPT" \
      --profile "$profile" \
      --output-dir "$out" \
      --device cuda:0 \
      --epochs 3 \
      --steps-per-epoch 250 \
      --batch-size 4 \
      --gradient-accumulation 4 \
      --eval-batch-size 4 \
      --image-size 384 \
      --retrieval-top-k 10 \
      --reference-mode masked \
      --train-mode head \
      --lr 2e-5 \
      --text-loss-weight 0.35 \
      --wrong-consistency-weight 0.25 \
      --threshold 0.5 \
      --max-val-cases 48 \
      --num-workers 2 \
      > "$out/train.log" 2>&1
  status=$?
  if [[ "$status" -ne 0 ]]; then
    echo "$(date -Is) input profile=$profile failed at 384 status=$status; fallback 320" | tee -a "$ROOT/queue.log"
    CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" "$SCRIPT" \
        --profile "$profile" \
        --output-dir "$out/fallback_320" \
        --device cuda:0 \
        --epochs 3 \
        --steps-per-epoch 250 \
        --batch-size 2 \
        --gradient-accumulation 8 \
        --eval-batch-size 2 \
        --image-size 320 \
        --retrieval-top-k 10 \
        --reference-mode masked \
        --train-mode head \
        --lr 2e-5 \
        --text-loss-weight 0.35 \
        --wrong-consistency-weight 0.25 \
        --threshold 0.5 \
        --max-val-cases 48 \
        --num-workers 2 \
        > "$out/fallback_320/train.log" 2>&1
    status=$?
  fi
  set -e
  echo "$(date -Is) done input profile=$profile status=$status" | tee -a "$ROOT/queue.log"
done
