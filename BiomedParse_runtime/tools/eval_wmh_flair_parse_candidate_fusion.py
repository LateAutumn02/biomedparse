"""Evaluate frozen text-guided BiomedParse with a specialist candidate model.

Amsterdam and Singapore cases are used only to select fusion parameters.
Utrecht is held out and reported as the final test split.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
SCRIPTS_ROOT = WORKSPACE / "scripts"
sys.path.insert(0, str(BIO_ROOT))
sys.path.insert(0, str(SCRIPTS_ROOT))

from eval_cvpr25_direct import evaluate_case, load_model  # noqa: E402
from lesion_patch_detector2d import TinyUNet, sliding_predict  # noqa: E402
from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402


DEFAULT_PARSE_CKPT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_CANDIDATE_CKPT = (
    WORKSPACE / "BiomedParse_runtime/train_outputs/wmh_flair_25d_20260606_105807/best.pt"
)
DEFAULT_OUT = (
    WORKSPACE
    / "BiomedParse_runtime/eval_outputs/tumor_f1_research/wmh_flair_parse_candidate_fusion"
)
VAL_IMG = WORKSPACE / "dataset/3D_val_npz"
VAL_GT = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"


def metric(gt: np.ndarray, pred: np.ndarray) -> dict:
    return evaluate_segmentation(
        gt_npz=gt.copy(),
        seg_npz=pred.astype(np.uint8).copy(),
        instance_label=1,
        class_ids=[1],
    )


def mean_metric(rows: list[dict], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def split_name(filename: str, split_rule: str) -> str:
    if split_rule == "wmh_center":
        return "test" if "_Utrecht_" in filename else "calibration"
    if split_rule == "lung_source":
        return "test" if "_lung_" in filename else "calibration"
    if split_rule == "lnq_index":
        case_id = int(filename.rsplit("-", 1)[-1].split(".", 1)[0])
        return "test" if case_id >= 700 else "calibration"
    raise ValueError(f"Unknown split rule: {split_rule}")


def fuse_candidate_with_parse(
    probability: np.ndarray,
    parse_mask: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    min_voxels: int,
    dilation: int,
    min_support: float,
) -> np.ndarray:
    candidate = probability >= low_threshold
    labels, count = ndimage.label(candidate)
    parse_binary = parse_mask > 0
    if dilation > 0:
        parse_support = ndimage.binary_dilation(parse_binary, iterations=dilation)
    else:
        parse_support = parse_binary

    fused = np.zeros(candidate.shape, dtype=np.uint8)
    for index in range(1, count + 1):
        component = labels == index
        size = int(component.sum())
        if size < min_voxels:
            continue
        support = float(parse_support[component].mean())
        confidence = float(probability[component].mean())
        if support >= min_support or confidence >= high_threshold:
            fused[component] = 1
    return fused


def cache_predictions(args, device: torch.device, cases: list[Path]):
    cache_dir = Path(args.out_dir) / "cache"
    parse_dir = cache_dir / "parse"
    prob_dir = cache_dir / "candidate_probability"
    parse_dir.mkdir(parents=True, exist_ok=True)
    prob_dir.mkdir(parents=True, exist_ok=True)

    missing_parse = [p for p in cases if not (parse_dir / p.name).exists()]
    if missing_parse:
        parse_model = load_model(str(args.parse_checkpoint), "biomedparse_3D").to(device).eval()
        for index, path in enumerate(missing_parse, start=1):
            _, pred = evaluate_case(
                parse_model,
                str(path),
                str(VAL_GT / path.name),
                device,
                slice_batch_size=args.parse_slice_batch_size,
                threshold=0.5,
                do_nms=True,
            )
            np.savez_compressed(parse_dir / path.name, segs=pred.astype(np.uint8))
            print(json.dumps({"parse_cached": index, "file": path.name}), flush=True)
        del parse_model
        torch.cuda.empty_cache()

    missing_prob = [p for p in cases if not (prob_dir / p.name).exists()]
    if missing_prob:
        checkpoint = torch.load(args.candidate_checkpoint, map_location="cpu")
        train_args = checkpoint["args"]
        context_slices = int(train_args.get("context_slices", 1))
        candidate_model = TinyUNet(int(train_args["width"]), context_slices).to(device)
        candidate_model.load_state_dict(checkpoint["model"])
        candidate_model.eval()
        for index, path in enumerate(missing_prob, start=1):
            image = np.load(path, allow_pickle=True)["imgs"]
            probability = sliding_predict(
                candidate_model,
                image,
                int(train_args["crop_size"]),
                args.candidate_stride,
                args.candidate_batch_size,
                context_slices,
                device,
            )
            np.savez_compressed(prob_dir / path.name, probability=probability.astype(np.float16))
            print(json.dumps({"candidate_cached": index, "file": path.name}), flush=True)
        del candidate_model
        torch.cuda.empty_cache()
    return parse_dir, prob_dir


def evaluate_params(cases, parse_dir, prob_dir, params):
    rows = []
    for path in cases:
        gt = np.load(VAL_GT / path.name, allow_pickle=True)["gts"]
        parse_mask = np.load(parse_dir / path.name, allow_pickle=True)["segs"]
        probability = np.load(prob_dir / path.name, allow_pickle=True)["probability"].astype(np.float32)
        pred = fuse_candidate_with_parse(probability, parse_mask, *params)
        rows.append({"file": path.name, **metric(gt, pred)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parse-checkpoint", default=str(DEFAULT_PARSE_CKPT))
    parser.add_argument("--candidate-checkpoint", default=str(DEFAULT_CANDIDATE_CKPT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--parse-slice-batch-size", type=int, default=1)
    parser.add_argument("--candidate-stride", type=int, default=64)
    parser.add_argument("--candidate-batch-size", type=int, default=32)
    parser.add_argument("--case-glob", default="MR_WMH_FLAIR_*.npz")
    parser.add_argument(
        "--split-rule",
        choices=["wmh_center", "lung_source", "lnq_index"],
        default="wmh_center",
    )
    parser.add_argument(
        "--fixed-params",
        default="",
        help="Comma-separated low,high,min_voxels,dilation,min_support; skips tuning.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = sorted(VAL_IMG.glob(args.case_glob))
    calibration = [p for p in cases if split_name(p.name, args.split_rule) == "calibration"]
    test = [p for p in cases if split_name(p.name, args.split_rule) == "test"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parse_dir, prob_dir = cache_predictions(args, device, cases)

    search_rows = []
    if args.fixed_params:
        values = [float(value) for value in args.fixed_params.split(",")]
        params = (values[0], values[1], int(values[2]), int(values[3]), values[4])
        rows = evaluate_params(calibration, parse_dir, prob_dir, params)
        search_rows.append(
            {
                "low_threshold": params[0],
                "high_threshold": params[1],
                "min_voxels": params[2],
                "dilation": params[3],
                "min_support": params[4],
                "calibration_f1": mean_metric(rows, "F1"),
                "calibration_dsc_tp": mean_metric(rows, "DSC_TP"),
                "selection": "fixed_transfer",
            }
        )
    else:
        grid = itertools.product(
            [0.55, 0.65, 0.75],
            [0.90],
            [8, 16, 24],
            [1],
            [0.01, 0.05, 0.10],
        )
        for params in grid:
            low, high, min_voxels, dilation, min_support = params
            if high <= low:
                continue
            rows = evaluate_params(calibration, parse_dir, prob_dir, params)
            search_rows.append(
                {
                    "low_threshold": low,
                    "high_threshold": high,
                    "min_voxels": min_voxels,
                    "dilation": dilation,
                    "min_support": min_support,
                    "calibration_f1": mean_metric(rows, "F1"),
                    "calibration_dsc_tp": mean_metric(rows, "DSC_TP"),
                    "selection": "calibration_search",
                }
            )
        search_rows.sort(
            key=lambda row: (row["calibration_f1"], row["calibration_dsc_tp"]),
            reverse=True,
        )
        best = search_rows[0]
        params = (
            best["low_threshold"],
            best["high_threshold"],
            best["min_voxels"],
            best["dilation"],
            best["min_support"],
        )
    best = search_rows[0]

    final_rows = []
    for split, split_cases in (("calibration", calibration), ("test", test)):
        fused_rows = evaluate_params(split_cases, parse_dir, prob_dir, params)
        for row in fused_rows:
            gt = np.load(VAL_GT / row["file"], allow_pickle=True)["gts"]
            parse_mask = np.load(parse_dir / row["file"], allow_pickle=True)["segs"]
            row.update(
                {
                    "split": split,
                    "parse_f1": metric(gt, parse_mask)["F1"],
                    "parse_dsc_tp": metric(gt, parse_mask)["DSC_TP"],
                    "fused_f1": row.pop("F1"),
                    "fused_dsc_tp": row.pop("DSC_TP"),
                }
            )
            final_rows.append(row)

    def summarize(split):
        rows = [row for row in final_rows if row["split"] == split]
        return {
            "n": len(rows),
            "parse_f1": mean_metric(rows, "parse_f1"),
            "fused_f1": mean_metric(rows, "fused_f1"),
            "f1_delta": mean_metric(rows, "fused_f1") - mean_metric(rows, "parse_f1"),
            "parse_dsc_tp": mean_metric(rows, "parse_dsc_tp"),
            "fused_dsc_tp": mean_metric(rows, "fused_dsc_tp"),
            "dsc_tp_delta": mean_metric(rows, "fused_dsc_tp") - mean_metric(rows, "parse_dsc_tp"),
        }

    summary = {
        "case_glob": args.case_glob,
        "split_rule": args.split_rule,
        "selected_params": best,
        "calibration": summarize("calibration"),
        "held_out_test": summarize("test"),
    }
    with (out_dir / "search_results.jsonl").open("w", encoding="utf-8") as f:
        for row in search_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "fusion_results.jsonl").open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "fusion_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
