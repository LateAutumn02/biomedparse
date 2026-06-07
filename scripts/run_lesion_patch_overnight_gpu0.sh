#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
GPU_ID="${GPU_ID:-0}"
TAG="$(date '+%Y%m%d_%H%M%S')"
ROOT_OUT="BiomedParse_runtime/train_outputs/lesion_patch_overnight_${TAG}"
ROOT_EVAL="BiomedParse_runtime/eval_outputs/lesion_patch_overnight_${TAG}"
LOG="${ROOT_OUT}/queue.log"
mkdir -p "$ROOT_OUT" "$ROOT_EVAL"

run_exp() {
  local name="$1"; shift
  local dataset="$1"; shift
  local crop="$1"; shift
  local stride="$1"; shift
  local steps="$1"; shift
  local width="$1"; shift
  local batch="$1"; shift
  local out="${ROOT_OUT}/${name}"
  local eval_root="${ROOT_EVAL}/${name}"
  echo "[$(date '+%F %T')] START ${name} dataset=${dataset} crop=${crop} stride=${stride} steps=${steps}" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/lesion_patch_detector2d.py train \
    --dataset "$dataset" --out-dir "$out" --crop-size "$crop" --steps "$steps" \
    --width "$width" --batch-size "$batch" --max-train-files 3500 --pos-ratio 0.85 \
    --pos-weight 8.0 --jitter "$((crop / 4))" --log-every 100 >> "$LOG" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] TRAIN_DONE ${name} rc=${rc}" | tee -a "$LOG"
  [ "$rc" -ne 0 ] && return "$rc"
  for thr in 0.35 0.45 0.55 0.65; do
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/lesion_patch_detector2d.py eval \
      --dataset "$dataset" --checkpoint "${out}/best.pt" --out-dir "${eval_root}/thr_${thr}" \
      --threshold "$thr" --stride "$stride" --min-voxels 16 --batch-size 64 >> "$LOG" 2>&1
  done
  echo "[$(date '+%F %T')] END ${name}" | tee -a "$LOG"
}

echo "[$(date '+%F %T')] overnight patch queue started" | tee -a "$LOG"
echo "outputs=${ROOT_OUT} eval=${ROOT_EVAL}" | tee -a "$LOG"

run_exp ct_lung_crop160 ct_lung 160 80 "${STEPS_LUNG1:-3000}" 32 32
run_exp ct_lung_crop224 ct_lung 224 112 "${STEPS_LUNG2:-2500}" 32 24
run_exp ct_lnq_crop160 ct_lnq 160 80 "${STEPS_LNQ:-3000}" 32 32
run_exp mr_wmh_crop160 mr_wmh 160 80 "${STEPS_WMH:-2200}" 32 32

echo "[$(date '+%F %T')] overnight patch queue finished" | tee -a "$LOG"
