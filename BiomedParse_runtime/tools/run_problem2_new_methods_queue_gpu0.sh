#!/usr/bin/env bash
set -euo pipefail

cd /media/data2/wujingming/biomedsegfm_challenge

PY="/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python"
TRAIN="BiomedParse_runtime/tools/train_hard_tumor_finetune.py"
EVAL="BiomedParse_runtime/tools/eval_hard_tumor_finetune.py"
ROOT="BiomedParse_runtime/eval_outputs/tumor_f1_research/new_methods_queue_$(date '+%Y%m%d_%H%M%S')"
TRAIN_ROOT="BiomedParse_runtime/train_outputs"
MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"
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

log "Problem 2 new-method queue root: ${ROOT}"
log "Queue policy: wait for GPU0 memory, then serial train/eval; failed task will not stop later tasks"
log "Eval screen cases per method: ${EVAL_MAX_CASES}"

# Method A: recall-biased positive BCE. Intended to reduce false negatives.
run_task "01_train_pos_bce_w3" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_pos_bce_w3" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.7 \
  --image-size 384 \
  --max-slices 2 \
  --slice-batch-size 1 \
  --train-mode adapters_mask \
  --seg-loss-mode pos_bce \
  --seg-pos-weight 3.0 \
  --amp bf16 \
  --log-every 20

run_eval_if_ckpt \
  "02_eval_pos_bce_w3" \
  "$TRAIN_ROOT/tumor_hard_finetune_pos_bce_w3/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_pos_bce_w3"

# Method B: BCE + Focal-Tversky, beta > alpha to penalise false negatives more.
run_task "03_train_focal_tversky" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_focal_tversky" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.7 \
  --image-size 384 \
  --max-slices 2 \
  --slice-batch-size 1 \
  --train-mode adapters_mask \
  --seg-loss-mode bce_focal_tversky \
  --tversky-coeff 0.4 \
  --tversky-alpha 0.3 \
  --tversky-beta 0.7 \
  --tversky-gamma 0.75 \
  --amp bf16 \
  --log-every 20

run_eval_if_ckpt \
  "04_eval_focal_tversky" \
  "$TRAIN_ROOT/tumor_hard_finetune_focal_tversky/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_focal_tversky"

# Method C: Focal-Tversky plus existence-margin detection supervision.
run_task "05_train_focal_tversky_margin" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_focal_tversky_margin" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.7 \
  --image-size 384 \
  --max-slices 2 \
  --slice-batch-size 1 \
  --train-mode adapters_mask \
  --seg-loss-mode bce_focal_tversky \
  --tversky-coeff 0.4 \
  --tversky-alpha 0.3 \
  --tversky-beta 0.7 \
  --tversky-gamma 0.75 \
  --existence-margin-coeff 0.2 \
  --existence-margin 1.0 \
  --amp bf16 \
  --log-every 20

run_eval_if_ckpt \
  "06_eval_focal_tversky_margin" \
  "$TRAIN_ROOT/tumor_hard_finetune_focal_tversky_margin/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_focal_tversky_margin"

# Method D: more z-context plus Focal-Tversky.
run_task "07_train_context4_focal_tversky" "$PY" "$TRAIN" \
  --output-dir "$TRAIN_ROOT/tumor_hard_finetune_context4_focal_tversky" \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --val-steps 80 \
  --hard-ratio 0.7 \
  --image-size 320 \
  --max-slices 4 \
  --slice-batch-size 1 \
  --train-mode adapters_mask \
  --seg-loss-mode bce_focal_tversky \
  --tversky-coeff 0.4 \
  --tversky-alpha 0.3 \
  --tversky-beta 0.7 \
  --tversky-gamma 0.75 \
  --amp bf16 \
  --log-every 20

run_eval_if_ckpt \
  "08_eval_context4_focal_tversky" \
  "$TRAIN_ROOT/tumor_hard_finetune_context4_focal_tversky/best.pt" \
  "adapters_mask" \
  "$ROOT/eval_context4_focal_tversky"

log "QUEUE COMPLETE"
