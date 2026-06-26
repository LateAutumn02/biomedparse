#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/media/data2/wujingming/biomedsegfm_challenge"
cd "$WORKSPACE"

GPU="${GPU:-0}"
PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
ROOT="${ROOT:-BiomedParse_runtime/train_outputs/reference_retrain_5profiles_input_20260617_mask_blend020}"
SCRIPT="BiomedParse_runtime/tools/train_reference_input_fusion_brats.py"
PROFILES=(brats_t2w_core brats_t1n_core brats_t2f_core brats_t2f_enhancing brats_t1n_enhancing)

mkdir -p "$ROOT"
for profile in "${PROFILES[@]}"; do
  out="$ROOT/$profile"
  mkdir -p "$out"
  echo "$(date -Is) start input-mask-blend profile=$profile gpu=$GPU" | tee -a "$ROOT/queue.log"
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
      --image-size 320 \
      --retrieval-top-k 20 \
      --reference-mode mask \
      --reference-alpha 0.2 \
      --train-mode head \
      --lr 1e-5 \
      --text-loss-weight 0.7 \
      --wrong-consistency-weight 0.6 \
      --threshold 0.5 \
      --max-val-cases 48 \
      --num-workers 2 \
      > "$out/train.log" 2>&1
  status=$?
  set -e
  echo "$(date -Is) done input-mask-blend profile=$profile status=$status" | tee -a "$ROOT/queue.log"
done
