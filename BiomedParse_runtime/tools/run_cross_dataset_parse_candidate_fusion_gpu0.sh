#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
SCRIPT="BiomedParse_runtime/tools/eval_wmh_flair_parse_candidate_fusion.py"
ROOT_OUT="BiomedParse_runtime/eval_outputs/tumor_f1_research/cross_dataset_parse_candidate_fusion"
mkdir -p "$ROOT_OUT"

run_eval() {
  local name="$1"
  shift
  local out="$ROOT_OUT/$name"
  mkdir -p "$out"
  echo "[$(date '+%F %T')] START $name" | tee -a "$ROOT_OUT/queue.log"
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$PY" "$SCRIPT" \
    --out-dir "$out" \
    --fixed-params "0.55,0.90,8,1,0.01" \
    "$@" > "$out/run.log" 2>&1
  echo "[$(date '+%F %T')] DONE $name" | tee -a "$ROOT_OUT/queue.log"
}

run_eval ct_lung_zero_tune \
  --case-glob "CT_LungLesions_*.npz" \
  --split-rule lung_source \
  --candidate-checkpoint \
    BiomedParse_runtime/train_outputs/lesion_patch_overnight_20260606_091208/ct_lung_crop224/best.pt \
  --candidate-stride 112

run_eval ct_lnq_zero_tune \
  --case-glob "CT_LNQ_*.npz" \
  --split-rule lnq_index \
  --candidate-checkpoint \
    BiomedParse_runtime/train_outputs/lesion_patch_overnight_20260606_091208/ct_lnq_crop160/best.pt \
  --candidate-stride 80

echo "[$(date '+%F %T')] CROSS-DATASET QUEUE COMPLETE" | tee -a "$ROOT_OUT/queue.log"
