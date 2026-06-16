#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY=/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python
EVAL=BiomedParse_runtime/tools/eval_reference_dense_attention_3d.py
TRAIN_ROOT=BiomedParse_runtime/train_outputs/reference_full_finetune_20260614
OUT_ROOT=BiomedParse_runtime/eval_outputs/reference_full_finetune_20260614
mkdir -p "$OUT_ROOT"

profiles=(
    brats_t1c_core
    brats_t2f_enhancing
    brats_t1n_cavity
    crossmoda_extra_meatal
)

for variant in ratio_025 ratio_050; do
    checkpoint="$TRAIN_ROOT/$variant/last.pt"
    completion_marker="$TRAIN_ROOT/$variant/epoch_05.pt"
    while [[ ! -f "$checkpoint" || ! -f "$completion_marker" ]]; do
        sleep 300
    done
done

for variant in ratio_025 ratio_050; do
    checkpoint="$TRAIN_ROOT/$variant/last.pt"
    for profile in "${profiles[@]}"; do
        output="$OUT_ROOT/${variant}_${profile}.jsonl"
        CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            "$PY" "$EVAL" \
            --profile "$profile" \
            --checkpoint "$checkpoint" \
            --output "$output" \
            --image-size 512 \
            --inference-batch-size "${EVAL_BATCH_SIZE:-2}" \
            --device cuda:0 \
            > "${output%.jsonl}.log" 2>&1
    done
done
