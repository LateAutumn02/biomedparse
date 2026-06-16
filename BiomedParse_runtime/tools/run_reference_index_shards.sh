#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY=/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python
TOOL=BiomedParse_runtime/tools/build_reference_vector_index.py
ROOT=BiomedParse_runtime/reference_indices_compact
LOG_ROOT="$ROOT/build_logs"
mkdir -p "$LOG_ROOT"
rm -f "$LOG_ROOT/ALL_DONE"

launch_shard() {
    local shard=$1
    local gpu=$2
    CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" "$TOOL" build \
        --all-root dataset/3D_train_npz \
        --output-root "$ROOT" \
        --positive-only \
        --batch-size 16 \
        --amp bf16 \
        --log-every 100 \
        --shard-id "$shard" \
        --num-shards 4 \
        > "$LOG_ROOT/shard_${shard}.log" 2>&1 &
    echo "$!" > "$LOG_ROOT/shard_${shard}.pid"
}

launch_shard 0 0
launch_shard 1 0
launch_shard 2 1
launch_shard 3 1

failed=0
for shard in 0 1 2 3; do
    if ! wait "$(cat "$LOG_ROOT/shard_${shard}.pid")"; then
        failed=1
    fi
done

if (( failed )); then
    exit 1
fi
touch "$LOG_ROOT/ALL_DONE"
