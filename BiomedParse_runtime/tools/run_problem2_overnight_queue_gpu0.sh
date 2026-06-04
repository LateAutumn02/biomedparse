#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
TRAIN="BiomedParse_runtime/tools/train_hard_tumor_finetune.py"
EVAL="BiomedParse_runtime/tools/eval_hard_tumor_finetune.py"
ROOT="BiomedParse_runtime/eval_outputs/tumor_f1_research/overnight_queue_$(date '+%Y%m%d_%H%M%S')"
TRAIN_ROOT="BiomedParse_runtime/train_outputs"
MIN_FREE_MIB="${MIN_FREE_MIB:-10000}"
SLEEP_SEC="${SLEEP_SEC:-60}"
EVAL_MAX_CASES="${EVAL_MAX_CASES:-120}"

mkdir -p "$ROOT"
MAIN_LOG="$ROOT/queue.log"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$MAIN_LOG"
}

wait_gpu0() {
  log "waiting for GPU0 with at least ${MIN_FREE_MIB} MiB free"
  while true; do
    used_total=$(nvidia-smi --id=0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
    used=$(echo "$used_total" | cut -d, -f1 | tr -d ' ')
    total=$(echo "$used_total" | cut -d, -f2 | tr -d ' ')
    free=$((total - used))
    if [ "$free" -ge "$MIN_FREE_MIB" ]; then
      log "GPU0 free=${free} MiB, starting next task"
      return 0
    fi
    sleep "$SLEEP_SEC"
  done
}

run_task() {
  local name="$1"
  shift
  local task_log="$ROOT/${name}.log"
  log "START ${name}"
  wait_gpu0
  set +e
  env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$@" > "$task_log" 2>&1
  status=$?
  set -e
  if [ "$status" -eq 0 ]; then
    log "DONE ${name}"
  else
    log "FAILED ${name}, exit=${status}; see ${task_log}"
  fi
}

run_eval_if_ckpt() {
  local name="$1"
  local ckpt="$2"
  local train_mode="$3"
  local out_dir="$4"
  shift 4
  if [ ! -f "$ckpt" ]; then
    log "SKIP ${name}: checkpoint missing: ${ckpt}"
    return 0
  fi
  run_task "$name" "$PY" "$EVAL" \
    --finetuned-checkpoint "$ckpt" \
    --train-mode "$train_mode" \
    --datasets "" \
    --max-cases "$EVAL_MAX_CASES" \
    --slice-batch-size 1 \
    --out-dir "$out_dir" \
    "$@"
}

log "Problem 2 overnight queue root: ${ROOT}"
log "Queue policy: serial on GPU0; failed task will not stop later tasks"
log "Evaluation max cases per method: ${EVAL_MAX_CASES}"

# 1. Evaluate the first hard-focused model.
run_eval_if_ckpt \
  "01_eval_adapters_mask_default" \
  "BiomedParse_runtime/train_outputs/tumor_hard_finetune/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_adapters_mask_default"

# 2. Evaluate the same model with a lower threshold for recall.
run_eval_if_ckpt \
  "02_eval_adapters_mask_threshold030" \
  "BiomedParse_runtime/train_outputs/tumor_hard_finetune/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_adapters_mask_threshold030" \
  --threshold 0.3

# 3. Evaluate the same model with lower threshold and NMS disabled.
run_eval_if_ckpt \
  "03_eval_adapters_mask_threshold030_no_nms" \
  "BiomedParse_runtime/train_outputs/tumor_hard_finetune/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_adapters_mask_threshold030_no_nms" \
  --threshold 0.3 \
  --disable-nms

# 4. Train a smaller adapters-only variant to check if mask_embed tuning caused F1 instability.
run_task "04_train_adapters_only" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_adapters_only" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.7 \
  --image-size 384 \
  --max-slices 2 \
  --slice-batch-size 1 \
  --train-mode adapters \
  --amp bf16 \
  --log-every 20

# 5. Evaluate adapters-only variant.
run_eval_if_ckpt \
  "05_eval_adapters_only_default" \
  "$TRAIN_ROOT/tumor_hard_finetune_adapters_only/best.pt" \
  "adapters" \
  "$ROOT/eval_adapters_only_default"

# 6. Train a recall-biased variant with more hard samples and fewer preserve samples.
run_task "06_train_adapters_mask_hard90" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_hard90" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.9 \
  --image-size 384 \
  --max-slices 2 \
  --slice-batch-size 1 \
  --train-mode adapters_mask \
  --amp bf16 \
  --log-every 20

# 7. Evaluate recall-biased variant.
run_eval_if_ckpt \
  "07_eval_adapters_mask_hard90_default" \
  "$TRAIN_ROOT/tumor_hard_finetune_hard90/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_adapters_mask_hard90_default"

# 8. Train a preserve-biased variant to test whether F1 can improve without DSC_TP regressions.
run_task "08_train_adapters_mask_hard50" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_hard50" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.5 \
  --image-size 384 \
  --max-slices 2 \
  --slice-batch-size 1 \
  --train-mode adapters_mask \
  --amp bf16 \
  --log-every 20

# 9. Evaluate preserve-biased variant.
run_eval_if_ckpt \
  "09_eval_adapters_mask_hard50_default" \
  "$TRAIN_ROOT/tumor_hard_finetune_hard50/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_adapters_mask_hard50_default"

# 10. Train a more-context variant: smaller spatial size, more slices.
run_task "10_train_adapters_mask_context4" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_context4" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.7 \
  --image-size 320 \
  --max-slices 4 \
  --slice-batch-size 1 \
  --train-mode adapters_mask \
  --amp bf16 \
  --log-every 20

# 11. Evaluate more-context variant.
run_eval_if_ckpt \
  "11_eval_adapters_mask_context4_default" \
  "$TRAIN_ROOT/tumor_hard_finetune_context4/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_adapters_mask_context4_default"

# 12. Train a broader decoder variant. This may OOM; if it fails, queue continues.
run_task "12_train_decoder_hard70" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_decoder" \
  --epochs 1 \
  --steps-per-epoch 800 \
  --val-steps 60 \
  --hard-ratio 0.7 \
  --image-size 320 \
  --max-slices 2 \
  --slice-batch-size 1 \
  --train-mode decoder \
  --amp bf16 \
  --log-every 20

# 13. Evaluate broader decoder variant.
run_eval_if_ckpt \
  "13_eval_decoder_hard70_default" \
  "$TRAIN_ROOT/tumor_hard_finetune_decoder/best.pt" \
  "decoder" \
  "$ROOT/eval_decoder_hard70_default"

log "QUEUE COMPLETE"
