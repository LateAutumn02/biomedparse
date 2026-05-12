import argparse
import json
import os
import time

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose
from hydra.core.global_hydra import GlobalHydra

from inference import merge_multiclass_masks, postprocess
from src.CVPR25_text_eval import evaluate_segmentation
from utils import process_input, process_output


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(os.path.dirname(REPO_ROOT))
DEFAULT_CKPT = os.path.join(WORKSPACE_ROOT, "BiomedParse_runtime", "biomedparse_v2.ckpt")
DEFAULT_IMG_DIR = os.path.join(WORKSPACE_ROOT, "dataset", "3D_val_npz")
DEFAULT_GT_DIR = os.path.join(WORKSPACE_ROOT, "dataset", "3D_val_gt", "3D_val_gt_text")
DEFAULT_OUT_DIR = os.path.join(WORKSPACE_ROOT, "BiomedParse_runtime", "eval_outputs", "cvpr25_direct_eval")


def _mean(values):
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def maybe_disable_boltzmann(module):
    changed = 0
    for child in module.modules():
        if hasattr(child, "boltzmann_sampling") and isinstance(child.boltzmann_sampling, dict):
            child.boltzmann_sampling = dict(child.boltzmann_sampling)
            child.boltzmann_sampling["do_boltzmann"] = False
            changed += 1
    return changed


def load_model(checkpoint, config_name):
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="configs/model", job_name="cvpr25_direct_eval", version_base=None)
    cfg = compose(config_name=config_name)
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(checkpoint)
    return model.eval()


def evaluate_case(
    model,
    img_path,
    gt_path,
    device,
    slice_batch_size,
    threshold=0.5,
    do_nms=True,
    nms_iou_threshold=0.5,
):
    npz_data = np.load(img_path, allow_pickle=True)
    imgs = npz_data["imgs"]
    text_prompts = npz_data["text_prompts"].item()

    ids = [int(_) for _ in text_prompts.keys() if _ != "instance_label"]
    ids.sort()
    text = "[SEP]".join([text_prompts[str(i)] for i in ids])

    imgs, pad_width, padded_size, valid_axis = process_input(imgs, 512)
    imgs = imgs.to(device).int()

    input_tensor = {
        "image": imgs.unsqueeze(0),
        "text": [text],
    }

    with torch.no_grad():
        output = model(input_tensor, mode="eval", slice_batch_size=slice_batch_size)

    mask_preds = output["predictions"]["pred_gmasks"]
    mask_preds = F.interpolate(
        mask_preds,
        size=(512, 512),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )

    mask_preds = postprocess(
        mask_preds,
        output["predictions"]["object_existence"],
        threshold=threshold,
        do_nms=do_nms,
        nms_iou_threshold=nms_iou_threshold,
    )
    mask_preds = merge_multiclass_masks(mask_preds, ids)
    mask_preds = process_output(mask_preds, pad_width, padded_size, valid_axis)

    gt = np.load(gt_path, allow_pickle=True)["gts"]
    metric = evaluate_segmentation(
        gt_npz=gt,
        seg_npz=mask_preds,
        instance_label=int(text_prompts["instance_label"]),
        class_ids=ids,
    )
    return metric, mask_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", default=DEFAULT_IMG_DIR)
    parser.add_argument("--gt-dir", default=DEFAULT_GT_DIR)
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--config-name", default="biomedparse_3D")
    parser.add_argument("--slice-batch-size", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--disable-nms", action="store_true")
    parser.add_argument("--nms-iou-threshold", type=float, default=0.5)
    parser.add_argument("--disable-boltzmann", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--save-preds", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    pred_dir = os.path.join(args.output_dir, "preds")
    if args.save_preds:
        os.makedirs(pred_dir, exist_ok=True)

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    model = load_model(args.checkpoint, args.config_name).to(device)
    if args.disable_boltzmann:
        changed = maybe_disable_boltzmann(model)
        print(json.dumps({"disable_boltzmann": True, "patched_modules": changed}, ensure_ascii=True), flush=True)
    print("Checkpoint loaded successfully!", flush=True)

    filenames = sorted([f for f in os.listdir(args.img_dir) if f.endswith(".npz")])
    if args.max_samples > 0:
        filenames = filenames[: args.max_samples]

    rows = []
    error_counts = {}
    error_examples = {}
    start = time.time()
    for idx, filename in enumerate(filenames, start=1):
        img_path = os.path.join(args.img_dir, filename)
        gt_path = os.path.join(args.gt_dir, filename)
        if not os.path.isfile(gt_path):
            key = "missing_gt"
            error_counts[key] = error_counts.get(key, 0) + 1
            error_examples.setdefault(key, filename)
            continue

        try:
            case_start = time.time()
            metric, pred = evaluate_case(
                model=model,
                img_path=img_path,
                gt_path=gt_path,
                device=device,
                slice_batch_size=args.slice_batch_size,
                threshold=args.threshold,
                do_nms=not args.disable_nms,
                nms_iou_threshold=args.nms_iou_threshold,
            )
            elapsed = time.time() - case_start
            row = {"file": filename, "seconds": round(elapsed, 3), **metric}
            rows.append(row)

            if args.save_preds:
                np.savez_compressed(os.path.join(pred_dir, filename), segs=pred)
        except Exception as exc:
            key = f"{type(exc).__name__}: {str(exc)[:180]}"
            error_counts[key] = error_counts.get(key, 0) + 1
            error_examples.setdefault(key, filename)
            metric = None

        running = {
            "done": idx,
            "total": len(filenames),
            "ok_cases": len(rows),
            "error_cases": int(sum(error_counts.values())),
            "mean_dsc": _mean([r["DSC"] for r in rows]),
            "mean_f1": _mean([r["F1"] for r in rows]),
            "mean_dsc_tp": _mean([r["DSC_TP"] for r in rows]),
            "elapsed_sec": round(time.time() - start, 3),
        }
        should_print = (
            idx == 1
            or idx == len(filenames)
            or (args.progress_every > 0 and idx % args.progress_every == 0)
            or metric is None
        )
        if should_print:
            print(json.dumps(running, ensure_ascii=True), flush=True)

        with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": {
                        "num_cases": len(rows),
                        "error_cases": int(sum(error_counts.values())),
                        "mean_dsc": _mean([r["DSC"] for r in rows]),
                        "mean_f1": _mean([r["F1"] for r in rows]),
                        "mean_dsc_tp": _mean([r["DSC_TP"] for r in rows]),
                        "elapsed_sec": round(time.time() - start, 3),
                    },
                    "errors": {
                        key: {
                            "count": error_counts[key],
                            "example_file": error_examples.get(key),
                        }
                        for key in sorted(error_counts)
                    },
                    "per_case": rows,
                },
                f,
                ensure_ascii=True,
                indent=2,
            )


if __name__ == "__main__":
    main()
