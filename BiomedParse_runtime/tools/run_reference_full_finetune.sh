#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY=/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python
TRAIN=BiomedParse_runtime/tools/train_reference_dense_multidataset.py
ROOT=BiomedParse_runtime/train_outputs/reference_full_finetune_20260614
mkdir -p "$ROOT"

launch() {
    local name=$1
    local gpu=$2
    local batch=$3
    local accumulation=$4
    local feature_ratio=$5
    local output="$ROOT/$name"
    mkdir -p "$output"
    CUDA_VISIBLE_DEVICES="$gpu" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" "$TRAIN" \
        --variant full \
        --output-dir "$output" \
        --device cuda:0 \
        --epochs 5 \
        --samples-per-dataset 256 \
        --batch-size "$batch" \
        --gradient-accumulation "$accumulation" \
        --image-size 512 \
        --retrieval-top-k 5 \
        --lr 5e-5 \
        --decoder-lr 1e-5 \
        --weight-decay 1e-4 \
        --rank-weight 0.2 \
        --rank-margin 0.2 \
        --counterfactual-weight 1.0 \
        --counterfactual-margin 0.2 \
        --text-loss-weight 0.25 \
        --negative-slice-ratio 0.2 \
        --existence-weight 0.1 \
        --reference-output-init-std 0.01 \
        --reference-feature-ratio "$feature_ratio" \
        > "$output/train.log" 2>&1 &
    echo "$!" > "$output/train.pid"
}

# GPU 0 has less free memory, so it uses a smaller physical batch.
launch ratio_050 0 3 5 0.50
launch ratio_025 1 4 4 0.25

wait "$(cat "$ROOT/ratio_050/train.pid")"
wait "$(cat "$ROOT/ratio_025/train.pid")"
