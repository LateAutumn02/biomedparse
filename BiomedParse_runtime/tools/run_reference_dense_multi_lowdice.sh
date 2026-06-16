#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY=/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python
TRAIN=BiomedParse_runtime/tools/train_reference_dense_attention_brats.py
EVAL=BiomedParse_runtime/tools/eval_reference_dense_attention_3d.py
RUN_ROOT=BiomedParse_runtime/train_outputs/reference_dense_multi_lowdice_20260612
EVAL_ROOT=BiomedParse_runtime/eval_outputs/reference_dense_multi_lowdice_20260612

mkdir -p "$RUN_ROOT" "$EVAL_ROOT"

for index in \
    BiomedParse_runtime/reference_indices/MRI__MR_BraTS-T2f/manifest.json \
    BiomedParse_runtime/reference_indices/MRI__MR_BraTS-T1n/manifest.json \
    BiomedParse_runtime/reference_indices/MRI__MR_T1c_crossMoDA_Tumor_Cochlea/manifest.json
do
    while [[ ! -f "$index" ]]; do
        sleep 30
    done
done

while true; do
    free_mib=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free_mib >= 2500 )); then
        break
    fi
    sleep 30
done

run_profile() {
    local profile=$1
    local output="$RUN_ROOT/$profile"
    mkdir -p "$output"
    CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" "$TRAIN" \
        --profile "$profile" \
        --device cuda:0 \
        --epochs 5 \
        --steps-per-epoch 200 \
        --image-size 512 \
        --max-val-cases 64 \
        --retrieval-top-k 5 \
        --output-dir "$output" \
        > "$output/train.log" 2>&1

    CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" "$EVAL" \
        --profile "$profile" \
        --checkpoint "$output/best_reference_gain.pt" \
        --output "$EVAL_ROOT/$profile.jsonl" \
        --image-size 512 \
        --device cuda:0 \
        > "$EVAL_ROOT/$profile.log" 2>&1
}

run_profile brats_t2f_enhancing
run_profile brats_t1n_cavity
run_profile crossmoda_extra_meatal
