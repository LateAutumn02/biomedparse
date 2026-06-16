#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY=/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python
TRAIN=BiomedParse_runtime/tools/train_reference_dense_multidataset.py
INDEX_DONE=BiomedParse_runtime/reference_indices_compact/build_logs/ALL_DONE
ROOT=BiomedParse_runtime/train_outputs/reference_dense_joint_ablation_20260613
mkdir -p "$ROOT"

while [[ ! -f "$INDEX_DONE" ]]; do
    sleep 60
done

index_count=$(find BiomedParse_runtime/reference_indices_compact \
    -mindepth 2 -maxdepth 2 -name manifest.json | wc -l)
if (( index_count < 60 )); then
    echo "Only $index_count compact dataset indices are available" >&2
    exit 1
fi

batch_for_gpu() {
    local gpu=$1
    local free_mib
    free_mib=$(nvidia-smi --id="$gpu" \
        --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free_mib >= 12000 )); then
        echo "16 1"
    elif (( free_mib >= 7000 )); then
        echo "8 2"
    else
        echo "4 4"
    fi
}

launch() {
    local variant=$1
    local gpu=$2
    shift 2
    local output="$ROOT/variant_${variant}"
    local batch_size accumulation
    read -r batch_size accumulation < <(batch_for_gpu "$gpu")
    mkdir -p "$output"
    CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" "$TRAIN" \
        --variant "$variant" \
        --output-dir "$output" \
        --device cuda:0 \
        --epochs 5 \
        --batches-per-epoch 20 \
        --batch-size "$batch_size" \
        --gradient-accumulation "$accumulation" \
        --image-size 512 \
        "$@" \
        > "$output/train.log" 2>&1 &
    echo "$!" > "$output/train.pid"
}

launch a 0 --lr 2e-4
launch b 1 \
    --lr 1e-4 \
    --rank-weight 0.2 \
    --consistency-weight 0.5 \
    --rank-margin 0.2

wait "$(cat "$ROOT/variant_a/train.pid")"
launch c 0 \
    --lr 5e-5 \
    --rank-weight 0.2 \
    --consistency-weight 0.5 \
    --text-loss-weight 0.5 \
    --rank-margin 0.2 \
    --adapter-rank 8

wait "$(cat "$ROOT/variant_b/train.pid")"
wait "$(cat "$ROOT/variant_c/train.pid")"
