"""Evaluate prompt-ensemble recall for tumor/instance cases without SAM.

The script rewrites only the text prompt of each selected validation NPZ into
temporary files, runs BiomedParse for each prompt variant, and evaluates:

- original prompt
- best single prompt among variants
- union of all prompt predictions

This is intended as the first problem-2 experiment: improve tumor F1 by recall
oriented prompting before adding any external refinement model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
sys.path.insert(0, str(BIO_ROOT))

from eval_cvpr25_direct import evaluate_case, load_model  # noqa: E402
from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402


DEFAULT_CASES = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_f1_worst_cases.tsv"
DEFAULT_IMG_DIR = WORKSPACE / "dataset/3D_val_npz"
DEFAULT_GT_DIR = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"
DEFAULT_CKPT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_OUT_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/prompt_ensemble"


def read_tsv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            vals = line.rstrip("\n").split("\t")
            if len(vals) == len(header):
                yield dict(zip(header, vals))


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def infer_modality(dataset: str, prompt: str) -> str:
    text = f"{dataset} {prompt}".lower()
    if "pet" in text:
        return "PET"
    if "mr" in text or "mri" in text:
        return "MRI"
    if "ct" in text or "computed tomography" in text:
        return "CT"
    return "medical image"


def canonical_target(name: str, prompt: str) -> str:
    text = f"{name} {prompt}".lower()
    rules = [
        (r"prostate", "prostate lesion"),
        (r"lung|pulmonary", "lung lesion"),
        (r"liver|hepatic", "liver lesion"),
        (r"pancrea", "pancreatic lesion"),
        (r"kidney|renal", "kidney lesion"),
        (r"colon", "colon lesion"),
        (r"lymph", "lymph node"),
        (r"white matter|wmh", "white matter hyperintensity"),
        (r"stroke|ischemic|ischaemic", "stroke lesion"),
        (r"brain|head", "brain tumor"),
        (r"covid", "COVID-19 infection"),
        (r"pet", "FDG-avid lesion"),
    ]
    for pat, target in rules:
        if re.search(pat, text):
            return target
    if "lesion" in text:
        return "lesion"
    if "tumor" in text or "neoplasm" in text or "cancer" in text:
        return "tumor"
    return clean_text(name)


def prompt_variants(row, max_prompts: int):
    original = clean_text(row["prompt"])
    target = canonical_target(row["name"], original)
    modality = infer_modality(row["dataset"], original)
    dataset = row["dataset"]

    variants = [
        original,
        target,
        f"{target} in {modality}",
        f"{target} segmentation",
        f"small {target}",
        f"abnormal {target}",
    ]

    if modality == "CT":
        variants.extend(
            [
                f"{target} on CT",
                f"{target} in contrast-enhanced CT",
                f"hypodense or enhancing {target}",
            ]
        )
    elif modality == "MRI":
        variants.extend(
            [
                f"{target} on MRI",
                f"hyperintense {target}",
                f"abnormal signal {target}",
            ]
        )
    elif modality == "PET":
        variants.extend(
            [
                "FDG-avid lesion",
                "metabolic lesion",
                "hypermetabolic lesion in PET",
            ]
        )

    if "AbdTumor" in dataset:
        variants.append(f"abdominal {target}")
    if "QIN-PROSTATE" in dataset:
        variants.extend(["prostate cancer lesion", "prostate tumor lesion"])
    if "LungLesions" in dataset:
        variants.extend(["pulmonary nodule", "lung nodule"])

    dedup = []
    seen = set()
    for text in variants:
        text = clean_text(text)
        key = text.lower()
        if text and key not in seen:
            dedup.append(text)
            seen.add(key)
    return dedup[:max_prompts]


def write_temp_npz(src: Path, dst: Path, prompt: str):
    data = np.load(src, allow_pickle=True)
    payload = {k: data[k] for k in data.files if k != "text_prompts"}
    payload["text_prompts"] = {"1": prompt, "instance_label": 1}
    np.savez_compressed(dst, **payload)


def eval_prompt(model, src_img: Path, tmp_img: Path, gt_path: Path, prompt: str, device, args):
    write_temp_npz(src_img, tmp_img, prompt)
    metric, pred = evaluate_case(
        model=model,
        img_path=str(tmp_img),
        gt_path=str(gt_path),
        device=device,
        slice_batch_size=args.slice_batch_size,
        threshold=args.threshold,
        do_nms=not args.disable_nms,
        nms_iou_threshold=args.nms_iou_threshold,
    )
    return metric, pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--img-dir", default=str(DEFAULT_IMG_DIR))
    parser.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--datasets", default="", help="Comma-separated dataset filter.")
    parser.add_argument("--max-cases", type=int, default=8)
    parser.add_argument("--max-prompts", type=int, default=6)
    parser.add_argument("--slice-batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--disable-nms", action="store_true")
    parser.add_argument("--nms-iou-threshold", type=float, default=0.5)
    parser.add_argument("--cuda-device", default="")
    args = parser.parse_args()

    if args.cuda_device:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp_npz"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    dataset_filter = {x.strip() for x in args.datasets.split(",") if x.strip()}
    candidates = []
    for row in read_tsv(Path(args.cases)):
        if dataset_filter and row["dataset"] not in dataset_filter:
            continue
        candidates.append(row)
        if len(candidates) >= args.max_cases:
            break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, "biomedparse_3D").to(device).eval()

    rows = []
    started = time.time()
    for idx, row in enumerate(candidates, start=1):
        src_img = Path(args.img_dir) / row["file"]
        gt_path = Path(args.gt_dir) / row["file"]
        variants = prompt_variants(row, args.max_prompts)
        prompt_metrics = []
        union_pred = None

        for pidx, prompt in enumerate(variants, start=1):
            tmp_img = tmp_dir / f"{Path(row['file']).stem}__prompt{pidx}.npz"
            try:
                torch.cuda.empty_cache()
                metric, pred = eval_prompt(model, src_img, tmp_img, gt_path, prompt, device, args)
                prompt_metrics.append({"prompt": prompt, **metric})
                binary = pred > 0
                union_pred = binary if union_pred is None else np.logical_or(union_pred, binary)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                prompt_metrics.append({"prompt": prompt, "error": "OOM", "detail": str(exc)[:160]})
            except Exception as exc:
                prompt_metrics.append({"prompt": prompt, "error": type(exc).__name__, "detail": str(exc)[:160]})

        union_metric = {"F1": float("nan"), "DSC_TP": float("nan"), "DSC": float("nan")}
        if union_pred is not None:
            gt = np.load(gt_path, allow_pickle=True)["gts"]
            union_seg = union_pred.astype(np.uint8)
            union_metric = evaluate_segmentation(gt, union_seg, instance_label=1, class_ids=[1])

        valid = [m for m in prompt_metrics if "error" not in m]
        best = max(valid, key=lambda m: float(m.get("F1", 0.0))) if valid else {}
        result = {
            "file": row["file"],
            "dataset": row["dataset"],
            "name": row["name"],
            "baseline_f1": float(row["F1"]),
            "baseline_dsc_tp": float(row["DSC_TP"]),
            "best_prompt": best.get("prompt", ""),
            "best_prompt_f1": float(best.get("F1", float("nan"))) if best else float("nan"),
            "best_prompt_dsc_tp": float(best.get("DSC_TP", float("nan"))) if best else float("nan"),
            "union_f1": float(union_metric.get("F1", float("nan"))),
            "union_dsc_tp": float(union_metric.get("DSC_TP", float("nan"))),
            "num_prompts": len(variants),
            "prompt_metrics": prompt_metrics,
            "elapsed_sec": round(time.time() - started, 3),
        }
        rows.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    with (out_dir / "prompt_ensemble_results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out_dir / "prompt_ensemble_summary.tsv").open("w", encoding="utf-8") as f:
        f.write("file\tdataset\tname\tbaseline_f1\tbest_prompt_f1\tunion_f1\tbaseline_dsc_tp\tbest_prompt_dsc_tp\tunion_dsc_tp\tbest_prompt\n")
        for row in rows:
            f.write(
                f"{row['file']}\t{row['dataset']}\t{row['name']}\t"
                f"{row['baseline_f1']:.6f}\t{row['best_prompt_f1']:.6f}\t{row['union_f1']:.6f}\t"
                f"{row['baseline_dsc_tp']:.6f}\t{row['best_prompt_dsc_tp']:.6f}\t{row['union_dsc_tp']:.6f}\t"
                f"{row['best_prompt']}\n"
            )

    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
