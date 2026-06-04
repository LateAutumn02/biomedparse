"""Evaluate hard-focused fine-tuned BiomedParse on low-F1 tumor cases."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
sys.path.insert(0, str(BIO_ROOT))
sys.path.insert(0, str(WORKSPACE / "BiomedParse_runtime/tools"))

from eval_cvpr25_direct import evaluate_case  # noqa: E402
from train_hard_tumor_finetune import build_model  # noqa: E402


DEFAULT_TARGETS = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_low_f1_val_targets.tsv"
DEFAULT_FINETUNED = WORKSPACE / "BiomedParse_runtime/train_outputs/tumor_hard_finetune/best.pt"
DEFAULT_BASE = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_IMG_DIR = WORKSPACE / "dataset/3D_val_npz"
DEFAULT_GT_DIR = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"
DEFAULT_OUT_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/hard_finetune_eval"


def read_targets(path: Path):
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def load_finetuned_model(args, device):
    model = build_model(
        Path(args.base_checkpoint),
        adapter_rank=args.adapter_rank,
        adapter_scale=args.adapter_scale,
        train_mode=args.train_mode,
    )
    ckpt = torch.load(args.finetuned_checkpoint, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        json.dumps(
            {
                "loaded": args.finetuned_checkpoint,
                "missing_keys": len(missing),
                "unexpected_keys": len(unexpected),
                "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
                "val_loss": ckpt.get("val_loss") if isinstance(ckpt, dict) else None,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return model.to(device).eval()


def summarize(rows):
    if not rows:
        return {}
    f1_base = np.array([float(r["baseline_f1"]) for r in rows], dtype=np.float32)
    f1_new = np.array([float(r["finetuned_f1"]) for r in rows], dtype=np.float32)
    dsc_base = np.array([float(r["baseline_dsc_tp"]) for r in rows], dtype=np.float32)
    dsc_new = np.array([float(r["finetuned_dsc_tp"]) for r in rows], dtype=np.float32)
    return {
        "n": len(rows),
        "baseline_mean_f1": float(f1_base.mean()),
        "finetuned_mean_f1": float(f1_new.mean()),
        "mean_f1_delta": float((f1_new - f1_base).mean()),
        "f1_improved": int((f1_new > f1_base).sum()),
        "f1_regressed": int((f1_new < f1_base).sum()),
        "baseline_mean_dsc_tp": float(dsc_base.mean()),
        "finetuned_mean_dsc_tp": float(dsc_new.mean()),
        "mean_dsc_tp_delta": float((dsc_new - dsc_base).mean()),
        "dsc_tp_regressed_gt_0_05": int(((dsc_new - dsc_base) < -0.05).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", default=str(DEFAULT_TARGETS))
    parser.add_argument("--finetuned-checkpoint", default=str(DEFAULT_FINETUNED))
    parser.add_argument("--base-checkpoint", default=str(DEFAULT_BASE))
    parser.add_argument("--img-dir", default=str(DEFAULT_IMG_DIR))
    parser.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--datasets", default="CT_AbdTumor", help="Comma-separated filter; empty = all.")
    parser.add_argument("--max-cases", type=int, default=40)
    parser.add_argument("--slice-batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--disable-nms", action="store_true")
    parser.add_argument("--adapter-rank", type=int, default=16)
    parser.add_argument("--adapter-scale", type=float, default=0.1)
    parser.add_argument("--train-mode", choices=["adapters", "adapters_mask", "decoder"], default="adapters_mask")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_filter = {x.strip() for x in args.datasets.split(",") if x.strip()}
    targets = read_targets(Path(args.targets))
    if dataset_filter:
        targets = [r for r in targets if r["dataset"] in dataset_filter]
    if args.max_cases > 0:
        targets = targets[: args.max_cases]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_finetuned_model(args, device)

    rows = []
    started = time.time()
    for idx, target in enumerate(targets, start=1):
        img_path = Path(args.img_dir) / target["file"]
        gt_path = Path(args.gt_dir) / target["file"]
        try:
            torch.cuda.empty_cache()
            metric, _ = evaluate_case(
                model=model,
                img_path=str(img_path),
                gt_path=str(gt_path),
                device=device,
                slice_batch_size=args.slice_batch_size,
                threshold=args.threshold,
                do_nms=not args.disable_nms,
            )
            row = {
                "file": target["file"],
                "dataset": target["dataset"],
                "name": target["name"],
                "baseline_f1": float(target["F1"]),
                "baseline_dsc_tp": float(target["DSC_TP"]),
                "finetuned_f1": float(metric["F1"]),
                "finetuned_dsc_tp": float(metric["DSC_TP"]),
                "f1_delta": float(metric["F1"]) - float(target["F1"]),
                "dsc_tp_delta": float(metric["DSC_TP"]) - float(target["DSC_TP"]),
                "elapsed_sec": round(time.time() - started, 3),
            }
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            row = {
                "file": target["file"],
                "dataset": target["dataset"],
                "name": target["name"],
                "baseline_f1": float(target["F1"]),
                "baseline_dsc_tp": float(target["DSC_TP"]),
                "error": "OOM",
                "detail": str(exc)[:200],
                "elapsed_sec": round(time.time() - started, 3),
            }
        except Exception as exc:
            row = {
                "file": target["file"],
                "dataset": target["dataset"],
                "name": target["name"],
                "baseline_f1": float(target["F1"]),
                "baseline_dsc_tp": float(target["DSC_TP"]),
                "error": type(exc).__name__,
                "detail": str(exc)[:200],
                "elapsed_sec": round(time.time() - started, 3),
            }
        rows.append(row)
        print(json.dumps({"done": idx, **row}, ensure_ascii=False), flush=True)

    result_path = out_dir / "hard_finetune_eval_results.jsonl"
    with result_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ok_rows = [r for r in rows if "error" not in r]
    summary = summarize(ok_rows)
    summary["error_cases"] = len(rows) - len(ok_rows)
    summary["datasets"] = sorted(dataset_filter) if dataset_filter else ["all"]
    summary["checkpoint"] = args.finetuned_checkpoint
    with (out_dir / "hard_finetune_eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({"summary": summary, "out_dir": str(out_dir)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
