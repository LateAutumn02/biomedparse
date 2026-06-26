#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/media/data2/wujingming/biomedsegfm_challenge"
cd "$WORKSPACE"

OUT="${1:-BiomedParse_runtime/train_outputs/reference_input_fusion_brats_t1c_enhancing_20260616}"
MIN_FREE_MIB="${MIN_FREE_MIB:-14000}"
POLL_SECONDS="${POLL_SECONDS:-60}"
PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
SCRIPT="BiomedParse_runtime/tools/train_reference_input_fusion_brats.py"

mkdir -p "$OUT"

select_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    awk -F, '
      BEGIN { best_idx = ""; best_free = -1 }
      {
        gsub(/ /, "", $1);
        gsub(/ /, "", $2);
        if ($2 + 0 > best_free) {
          best_free = $2 + 0;
          best_idx = $1;
        }
      }
      END { print best_idx " " best_free }
    '
}

while true; do
  read -r gpu free_mib < <(select_gpu)
  echo "$(date -Is) best_gpu=${gpu} free_mib=${free_mib}" >> "$OUT/launcher.log"
  if [[ "$free_mib" -ge "$MIN_FREE_MIB" ]]; then
    echo "$(date -Is) launching primary on gpu ${gpu}" >> "$OUT/launcher.log"
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" "$SCRIPT" \
        --output-dir "$OUT" \
        --device cuda:0 \
        --epochs 5 \
        --steps-per-epoch 400 \
        --batch-size 2 \
        --gradient-accumulation 8 \
        --eval-batch-size 4 \
        --image-size 384 \
        --reference-mode masked \
        --train-mode head \
        --lr 2e-5 \
        --text-loss-weight 0.35 \
        --wrong-consistency-weight 0.25 \
        --max-val-cases 64 \
        --num-workers 2 \
        > "$OUT/train.log" 2>&1
    status=$?
    set -e
    if [[ "$status" -eq 0 ]]; then
      echo "$(date -Is) primary finished" >> "$OUT/launcher.log"
      exit 0
    fi

    echo "$(date -Is) primary failed status=${status}; launching fallback" >> "$OUT/launcher.log"
    mkdir -p "$OUT/fallback_320_b1"
    CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" "$SCRIPT" \
        --output-dir "$OUT/fallback_320_b1" \
        --device cuda:0 \
        --epochs 5 \
        --steps-per-epoch 400 \
        --batch-size 1 \
        --gradient-accumulation 16 \
        --eval-batch-size 2 \
        --image-size 320 \
        --reference-mode masked \
        --train-mode head \
        --lr 2e-5 \
        --text-loss-weight 0.35 \
        --wrong-consistency-weight 0.25 \
        --max-val-cases 64 \
        --num-workers 2 \
        > "$OUT/fallback_320_b1/train.log" 2>&1
    echo "$(date -Is) fallback finished" >> "$OUT/launcher.log"
    exit 0
  fi
  sleep "$POLL_SECONDS"
done
