#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

OUT_ROOT="${OUT_ROOT:-BiomedParse_runtime/train_outputs/external_prostate158_adapter}"
EVAL_ROOT="${EVAL_ROOT:-BiomedParse_runtime/eval_outputs/external_prostate158_adapter}"
LOG="${OUT_ROOT}/queue.log"
PY="${PY:-/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python}"
mkdir -p "$OUT_ROOT" "$EVAL_ROOT"

GPU_ID="${GPU_ID:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-15000}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$LOG"
}

gpu_free() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' '
}

wait_for_gpu() {
  while true; do
    free="$(gpu_free)"
    if [ "${free:-0}" -ge "$MIN_FREE_MIB" ]; then
      log "GPU${GPU_ID} free=${free} MiB, starting"
      return 0
    fi
    log "waiting: GPU${GPU_ID} free=${free} MiB < ${MIN_FREE_MIB} MiB"
    sleep 60
  done
}

wait_for_gpu

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" BiomedParse_runtime/tools/train_hard_tumor_finetune.py \
  --hard-manifest dataset/3D_external_npz/Prostate158/prostate158_train_manifest.tsv \
  --preserve-manifest BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_preserve_train_manifest.tsv \
  --output-dir "$OUT_ROOT" \
  --epochs 1 \
  --steps-per-epoch "${STEPS_PER_EPOCH:-120}" \
  --val-steps "${VAL_STEPS:-30}" \
  --hard-ratio 0.8 \
  --image-size "${IMAGE_SIZE:-256}" \
  --max-slices "${MAX_SLICES:-1}" \
  --slice-batch-size 1 \
  --train-mode "${TRAIN_MODE:-adapters}" \
  --adapter-rank "${ADAPTER_RANK:-8}" \
  --adapter-scale "${ADAPTER_SCALE:-0.1}" \
  --amp bf16 \
  --log-every 10 \
  >>"$LOG" 2>&1

train_rc=$?
log "train exit=${train_rc}"
if [ "$train_rc" -ne 0 ]; then
  exit "$train_rc"
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/eval_external_manifest.py \
  --manifest dataset/3D_external_npz/Prostate158/prostate158_val_manifest.tsv \
  --checkpoint BiomedParse_runtime/biomedparse_v2.ckpt \
  --checkpoint-kind base \
  --out-dir "$EVAL_ROOT/base_external_val" \
  --max-cases "${EVAL_MAX_CASES:-20}" \
  --slice-batch-size 1 \
  >>"$LOG" 2>&1

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" scripts/eval_external_manifest.py \
  --manifest dataset/3D_external_npz/Prostate158/prostate158_val_manifest.tsv \
  --checkpoint "$OUT_ROOT/best.pt" \
  --checkpoint-kind finetuned \
  --out-dir "$EVAL_ROOT/finetuned_external_val" \
  --max-cases "${EVAL_MAX_CASES:-20}" \
  --slice-batch-size 1 \
  --train-mode "${TRAIN_MODE:-adapters}" \
  --adapter-rank "${ADAPTER_RANK:-8}" \
  --adapter-scale "${ADAPTER_SCALE:-0.1}" \
  >>"$LOG" 2>&1

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" BiomedParse_runtime/tools/eval_hard_tumor_finetune.py \
  --targets BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_low_f1_val_targets.tsv \
  --finetuned-checkpoint "$OUT_ROOT/best.pt" \
  --out-dir "$EVAL_ROOT/original_low_f1_qin_prostate" \
  --datasets MR_QIN-PROSTATE-Lesion \
  --max-cases 6 \
  --slice-batch-size 1 \
  --train-mode "${TRAIN_MODE:-adapters}" \
  --adapter-rank "${ADAPTER_RANK:-8}" \
  --adapter-scale "${ADAPTER_SCALE:-0.1}" \
  >>"$LOG" 2>&1

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 "$PY" BiomedParse_runtime/tools/eval_hard_tumor_finetune.py \
  --targets BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_low_f1_val_targets.tsv \
  --finetuned-checkpoint "$OUT_ROOT/best.pt" \
  --out-dir "$EVAL_ROOT/original_preserve_gtvp" \
  --datasets CT_GTVpEnhance,CT_GTVpNCCT \
  --max-cases 8 \
  --slice-batch-size 1 \
  --train-mode "${TRAIN_MODE:-adapters}" \
  --adapter-rank "${ADAPTER_RANK:-8}" \
  --adapter-scale "${ADAPTER_SCALE:-0.1}" \
  >>"$LOG" 2>&1

log "queue finished"
