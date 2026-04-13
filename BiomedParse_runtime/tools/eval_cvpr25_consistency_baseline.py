from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BIO_ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge/reproduction/BiomedParse")
WORKSPACE_ROOT = BIO_ROOT.parents[1]
DEFAULT_CKPT = WORKSPACE_ROOT / "BiomedParse_runtime" / "biomedparse_v2.ckpt"
DEFAULT_IMG_DIR = WORKSPACE_ROOT / "dataset" / "3D_val_npz"
DEFAULT_GT_DIR = WORKSPACE_ROOT / "dataset" / "3D_val_gt" / "3D_val_gt_text"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "BiomedParse_runtime" / "eval_outputs" / "consistency_baseline_20260413"

if str(BIO_ROOT) not in sys.path:
    sys.path.insert(0, str(BIO_ROOT))

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import hydra  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402

from inference import merge_multiclass_masks, postprocess  # noqa: E402
from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402
from utils import process_input, process_output  # noqa: E402

from volume_postprocess import refine_volume_masks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BiomedParse with no-training 3D consistency postprocessing")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config-name", default="biomedparse_3D")
    parser.add_argument("--slice-batch-size", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--min-component-voxels", type=int, default=64)
    parser.add_argument("--max-area-ratio", type=float, default=4.0)
    parser.add_argument("--save-preds", action="store_true")
    return parser.parse_args()


def _mean(values: list[float]) -> float:
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def load_model(checkpoint: Path, config_name: str, device: torch.device):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(BIO_ROOT / "configs" / "model"), job_name="consistency_baseline", version_base=None):
        cfg = compose(config_name=config_name)
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    return model.to(device).eval()


def predict_case(model, device: torch.device, img_path: Path, slice_batch_size: int):
    npz_data = np.load(img_path, allow_pickle=True)
    imgs = npz_data["imgs"]
    text_prompts = npz_data["text_prompts"].item()

    ids = sorted(int(k) for k in text_prompts.keys() if k != "instance_label")
    text = "[SEP]".join([text_prompts[str(i)] for i in ids])

    imgs, pad_width, padded_size, valid_axis = process_input(imgs, 512)
    imgs = imgs.to(device).int()

    with torch.no_grad():
        output = model({"image": imgs.unsqueeze(0), "text": [text]}, mode="eval", slice_batch_size=slice_batch_size)

    mask_preds = output["predictions"]["pred_gmasks"]
    mask_preds = F.interpolate(mask_preds, size=(512, 512), mode="bicubic", align_corners=False, antialias=True)
    mask_preds = postprocess(mask_preds, output["predictions"]["object_existence"])
    return mask_preds, ids, text_prompts, pad_width, padded_size, valid_axis


def finalize_prediction(mask_preds, ids, pad_width, padded_size, valid_axis, *, min_component_voxels: int, max_area_ratio: float, apply_refine: bool):
    if apply_refine:
        mask_preds = refine_volume_masks(
            mask_preds,
            min_component_voxels=min_component_voxels,
            max_area_ratio=max_area_ratio,
        )
    mask_preds = merge_multiclass_masks(mask_preds, ids)
    mask_preds = process_output(mask_preds, pad_width, padded_size, valid_axis)
    return mask_preds


def evaluate_prediction(gt_path: Path, text_prompts: dict[str, str], ids: list[int], mask_preds: np.ndarray) -> dict:
    gt = np.load(gt_path, allow_pickle=True)["gts"]
    return evaluate_segmentation(
        gt_npz=gt,
        seg_npz=mask_preds,
        instance_label=int(text_prompts["instance_label"]),
        class_ids=ids,
    )


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_pred_dir = args.output_dir / "preds_baseline"
    refined_pred_dir = args.output_dir / "preds_refined"
    if args.save_preds:
        baseline_pred_dir.mkdir(parents=True, exist_ok=True)
        refined_pred_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    model = load_model(args.checkpoint, args.config_name, device)
    print("Checkpoint loaded successfully!", flush=True)

    filenames = sorted(f for f in os.listdir(args.img_dir) if f.endswith(".npz"))
    if args.cases:
        requested = set(args.cases)
        filenames = [f for f in filenames if f in requested]
    if args.max_samples > 0:
        filenames = filenames[: args.max_samples]

    rows: list[dict] = []
    start = time.time()
    for idx, filename in enumerate(filenames, start=1):
        img_path = args.img_dir / filename
        gt_path = args.gt_dir / filename
        if not gt_path.is_file():
            continue

        case_start = time.time()
        raw_masks, ids, text_prompts, pad_width, padded_size, valid_axis = predict_case(
            model=model,
            device=device,
            img_path=img_path,
            slice_batch_size=args.slice_batch_size,
        )

        baseline_pred = finalize_prediction(
            raw_masks.clone(),
            ids,
            pad_width,
            padded_size,
            valid_axis,
            min_component_voxels=args.min_component_voxels,
            max_area_ratio=args.max_area_ratio,
            apply_refine=False,
        )
        refined_pred = finalize_prediction(
            raw_masks.clone(),
            ids,
            pad_width,
            padded_size,
            valid_axis,
            min_component_voxels=args.min_component_voxels,
            max_area_ratio=args.max_area_ratio,
            apply_refine=True,
        )

        baseline_metric = evaluate_prediction(gt_path, text_prompts, ids, baseline_pred)
        refined_metric = evaluate_prediction(gt_path, text_prompts, ids, refined_pred)
        elapsed = round(time.time() - case_start, 3)

        row = {
            "file": filename,
            "seconds": elapsed,
            "baseline": baseline_metric,
            "refined": refined_metric,
            "delta": {
                "DSC": refined_metric.get("DSC", float("nan")) - baseline_metric.get("DSC", float("nan")),
                "F1": refined_metric.get("F1", float("nan")) - baseline_metric.get("F1", float("nan")),
                "DSC_TP": refined_metric.get("DSC_TP", float("nan")) - baseline_metric.get("DSC_TP", float("nan")),
            },
        }
        rows.append(row)

        if args.save_preds:
            np.savez_compressed(baseline_pred_dir / filename, segs=baseline_pred)
            np.savez_compressed(refined_pred_dir / filename, segs=refined_pred)

        should_print = (
            idx == 1
            or idx == len(filenames)
            or (args.progress_every > 0 and idx % args.progress_every == 0)
        )
        if should_print:
            running = {
                "done": idx,
                "total": len(filenames),
                "baseline_mean_dsc": _mean([r["baseline"]["DSC"] for r in rows]),
                "refined_mean_dsc": _mean([r["refined"]["DSC"] for r in rows]),
                "mean_delta_dsc": _mean([r["delta"]["DSC"] for r in rows]),
                "elapsed_sec": round(time.time() - start, 3),
            }
            print(json.dumps(running, ensure_ascii=True), flush=True)

        with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": {
                        "min_component_voxels": args.min_component_voxels,
                        "max_area_ratio": args.max_area_ratio,
                        "slice_batch_size": args.slice_batch_size,
                    },
                    "summary": {
                        "num_cases": len(rows),
                        "baseline_mean_dsc": _mean([r["baseline"]["DSC"] for r in rows]),
                        "baseline_mean_f1": _mean([r["baseline"]["F1"] for r in rows]),
                        "baseline_mean_dsc_tp": _mean([r["baseline"]["DSC_TP"] for r in rows]),
                        "refined_mean_dsc": _mean([r["refined"]["DSC"] for r in rows]),
                        "refined_mean_f1": _mean([r["refined"]["F1"] for r in rows]),
                        "refined_mean_dsc_tp": _mean([r["refined"]["DSC_TP"] for r in rows]),
                        "mean_delta_dsc": _mean([r["delta"]["DSC"] for r in rows]),
                        "mean_delta_f1": _mean([r["delta"]["F1"] for r in rows]),
                        "mean_delta_dsc_tp": _mean([r["delta"]["DSC_TP"] for r in rows]),
                        "elapsed_sec": round(time.time() - start, 3),
                    },
                    "per_case": rows,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
