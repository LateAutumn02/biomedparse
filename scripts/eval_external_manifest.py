#!/usr/bin/env python3
"""Evaluate a BiomedParse checkpoint on an external NPZ manifest."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


WORKSPACE = Path(__file__).resolve().parents[1]
BIO_ROOT = WORKSPACE / "BiomedParse"
TOOLS_ROOT = WORKSPACE / "BiomedParse_runtime/tools"
sys.path.insert(0, str(BIO_ROOT))
sys.path.insert(0, str(TOOLS_ROOT))

from eval_cvpr25_direct import evaluate_case, load_model  # noqa: E402
from train_hard_tumor_finetune import build_model  # noqa: E402


def read_manifest(path: Path, max_cases: int):
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if max_cases > 0:
        rows = rows[:max_cases]
    return rows


def load_finetuned(args, device):
    model = build_model(
        Path(args.base_checkpoint),
        adapter_rank=args.adapter_rank,
        adapter_scale=args.adapter_scale,
        train_mode=args.train_mode,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def mean(rows, key):
    vals = [float(r[key]) for r in rows if key in r and r[key] == r[key]]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-checkpoint", default=str(WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint-kind", choices=["base", "finetuned"], default="base")
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--slice-batch-size", type=int, default=1)
    parser.add_argument("--adapter-rank", type=int, default=16)
    parser.add_argument("--adapter-scale", type=float, default=0.1)
    parser.add_argument("--train-mode", choices=["adapters", "adapters_mask", "decoder"], default="adapters_mask")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--disable-nms", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.checkpoint_kind == "base":
        model = load_model(args.checkpoint, "biomedparse_3D").to(device)
    else:
        model = load_finetuned(args, device)

    rows = []
    started = time.time()
    for idx, row in enumerate(read_manifest(Path(args.manifest), args.max_cases), start=1):
        img_path = WORKSPACE / row["file"]
        try:
            torch.cuda.empty_cache()
            metric, _ = evaluate_case(
                model=model,
                img_path=str(img_path),
                gt_path=str(img_path),
                device=device,
                slice_batch_size=args.slice_batch_size,
                threshold=args.threshold,
                do_nms=not args.disable_nms,
            )
            result = {**row, **metric, "elapsed_sec": round(time.time() - started, 3)}
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            result = {**row, "error": "OOM", "detail": str(exc)[:200], "elapsed_sec": round(time.time() - started, 3)}
        except Exception as exc:
            result = {**row, "error": type(exc).__name__, "detail": str(exc)[:200], "elapsed_sec": round(time.time() - started, 3)}
        rows.append(result)
        print(json.dumps({"done": idx, **result}, ensure_ascii=False), flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {
        "n": len(ok),
        "error_cases": len(rows) - len(ok),
        "mean_dsc": mean(ok, "DSC"),
        "mean_f1": mean(ok, "F1"),
        "mean_dsc_tp": mean(ok, "DSC_TP"),
        "checkpoint": args.checkpoint,
        "checkpoint_kind": args.checkpoint_kind,
    }
    with (out_dir / "external_eval_results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "external_eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({"summary": summary, "out_dir": str(out_dir)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
