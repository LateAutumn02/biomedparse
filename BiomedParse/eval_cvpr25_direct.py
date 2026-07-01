import argparse
import json
import os
import time
from collections import defaultdict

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
WORKSPACE_ROOT = os.path.dirname(REPO_ROOT)
DEFAULT_CKPT = os.path.join(WORKSPACE_ROOT, "BiomedParse_runtime", "biomedparse_v2.ckpt")
DEFAULT_IMG_DIR = os.path.join(WORKSPACE_ROOT, "dataset", "3D_val_npz")
DEFAULT_GT_DIR = os.path.join(WORKSPACE_ROOT, "dataset", "3D_val_gt", "3D_val_gt_text")
DEFAULT_OUT_DIR = os.path.join(WORKSPACE_ROOT, "BiomedParse_runtime", "eval_outputs", "cvpr25_direct_eval")

DATASET_PREFIXES = [
    "CT_COVID-19-20-CT-SegChallenge",
    "CT_COVID19-CT-Seg-Bench",
    "CT_totalseg-vertebrae",
    "CT_AbdomenAtlas",
    "CT_AirwayTree",
    "CT_LungLesions",
    "CT_LungMasks",
    "CT_TCIA-LCTSC",
    "CT_AbdTumor",
    "CT_GTVpEnhance",
    "CT_GTVpNCCT",
    "CT_HaN-Seg",
    "CT_TotalSeg",
    "MR_QIN-PROSTATE-Lesion",
    "MR_QIN-PROSTATE-Prostate",
    "MR_ProstateADC",
    "MR_ProstateT2",
    "MR_heart-ACDC",
    "MR_crossmoda",
    "MR_AMOSMR",
    "MR_BraTS-T1c",
    "MR_BraTS-T1n",
    "MR_BraTS-T2f",
    "MR_BraTS-T2w",
    "MR_CHAOS-T1",
    "MR_CHAOS-T2",
    "MR_Heart",
    "MR_ISLES2022",
    "MR_Spider",
    "MR_WMH",
    "MR_totalseg",
    "US_Cardiac",
    "US_Low-limb-Leg10",
    "US_Low-limb-Leg11",
    "US_Low-limb-Leg12",
    "US_Low-limb-Leg15",
    "US_Low-limb-Leg16",
    "US_Low-limb-Leg19",
    "US_Low-limb-Leg28",
    "US_Low-limb-Leg35",
    "US_Low-limb-Leg40",
    "US_Low-limb-Leg44",
    "Microscopy_SELMA3D",
    "PET_autoPET",
    "CT_AMOS",
    "CT_Aorta",
    "CT_LNQ",
    "MR_Head",
]


def _mean(values):
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _median(values):
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    return float(np.median(vals)) if vals else float("nan")


def _min(values):
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    return float(np.min(vals)) if vals else float("nan")


def _max(values):
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    return float(np.max(vals)) if vals else float("nan")


def dataset_name(filename):
    stem = filename[:-4] if filename.endswith(".npz") else filename
    for prefix in DATASET_PREFIXES:
        if stem.startswith(prefix + "_") or stem == prefix:
            return prefix
    return "_".join(stem.split("_")[:2])


def _safe_metric(row, key):
    value = row.get(key)
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def summarize_by_dataset(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)

    summary = []
    for dataset, items in sorted(grouped.items()):
        dsc_values = [_safe_metric(r, "DSC") for r in items]
        summary.append(
            {
                "dataset": dataset,
                "num_cases": len(items),
                "mean_dsc": _mean(dsc_values),
                "median_dsc": _median(dsc_values),
                "min_dsc": _min(dsc_values),
                "max_dsc": _max(dsc_values),
                "mean_f1": _mean([_safe_metric(r, "F1") for r in items]),
                "mean_dsc_tp": _mean([_safe_metric(r, "DSC_TP") for r in items]),
                "mean_seconds": _mean([_safe_metric(r, "seconds") for r in items]),
            }
        )
    return summary


def write_tsv(path, rows, fields):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(fields) + "\n")
        for row in rows:
            values = []
            for field in fields:
                value = row.get(field, "")
                if isinstance(value, float):
                    value = "nan" if np.isnan(value) else f"{value:.6f}"
                values.append(str(value))
            f.write("\t".join(values) + "\n")


def write_outputs(output_dir, rows, error_counts, error_examples, elapsed_sec, args):
    dataset_summary = summarize_by_dataset(rows)
    summary = {
        "num_cases": len(rows),
        "num_datasets": len(dataset_summary),
        "error_cases": int(sum(error_counts.values())),
        "mean_dsc": _mean([r["DSC"] for r in rows]),
        "mean_f1": _mean([r["F1"] for r in rows]),
        "mean_dsc_tp": _mean([r["DSC_TP"] for r in rows]),
        "elapsed_sec": round(elapsed_sec, 3),
        "checkpoint": args.checkpoint,
        "img_dir": args.img_dir,
        "gt_dir": args.gt_dir,
        "slice_batch_size": args.slice_batch_size,
        "threshold": args.threshold,
        "nms": not args.disable_nms,
        "nms_iou_threshold": args.nms_iou_threshold,
        "disable_boltzmann": args.disable_boltzmann,
    }
    errors = {
        key: {
            "count": error_counts[key],
            "example_file": error_examples.get(key),
        }
        for key in sorted(error_counts)
    }

    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "dataset_summary": dataset_summary,
                "errors": errors,
                "per_case": rows,
            },
            f,
            ensure_ascii=True,
            indent=2,
        )

    with open(os.path.join(output_dir, "per_case_metrics.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    write_tsv(
        os.path.join(output_dir, "dataset_summary.tsv"),
        dataset_summary,
        [
            "dataset",
            "num_cases",
            "mean_dsc",
            "median_dsc",
            "min_dsc",
            "max_dsc",
            "mean_f1",
            "mean_dsc_tp",
            "mean_seconds",
        ],
    )

    with open(os.path.join(output_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("# Base BiomedParse Dataset Evaluation\n\n")
        f.write("This report evaluates the original BiomedParse checkpoint directly on `dataset/3D_val_npz` with GT from `dataset/3D_val_gt/3D_val_gt_text`.\n\n")
        f.write("## Overall\n\n")
        f.write(f"- Cases: {summary['num_cases']}\n")
        f.write(f"- Datasets: {summary['num_datasets']}\n")
        f.write(f"- Error cases: {summary['error_cases']}\n")
        f.write(f"- Mean DSC: {summary['mean_dsc']:.6f}\n")
        f.write(f"- Mean F1: {summary['mean_f1']:.6f}\n")
        f.write(f"- Mean DSC_TP: {summary['mean_dsc_tp']:.6f}\n")
        f.write(f"- Elapsed seconds: {summary['elapsed_sec']:.3f}\n\n")
        f.write("## Dataset Summary\n\n")
        f.write("| Dataset | Cases | Mean DSC | Median DSC | Min DSC | Max DSC | Mean F1 | Mean DSC_TP |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in dataset_summary:
            f.write(
                "| {dataset} | {num_cases} | {mean_dsc:.4f} | {median_dsc:.4f} | {min_dsc:.4f} | {max_dsc:.4f} | {mean_f1:.4f} | {mean_dsc_tp:.4f} |\n".format(
                    **row
                )
            )
        if errors:
            f.write("\n## Errors\n\n")
            for key, item in errors.items():
                f.write(f"- `{key}`: {item['count']} cases, example `{item['example_file']}`\n")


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


def evaluate_case_prompt_chunked(
    model,
    img_path,
    gt_path,
    device,
    slice_batch_size,
    prompt_chunk_size,
    threshold=0.5,
    amp_dtype="",
):
    """Evaluate a multi-prompt case by splitting prompts to reduce GPU memory."""
    npz_data = np.load(img_path, allow_pickle=True)
    imgs = npz_data["imgs"]
    text_prompts = npz_data["text_prompts"].item()

    ids = sorted(int(k) for k in text_prompts if k != "instance_label")
    imgs, pad_width, padded_size, valid_axis = process_input(imgs, 512)
    imgs = imgs.to(device).int()

    n_slices = int(imgs.shape[0])
    best_prob = torch.full((n_slices, 512, 512), 0.5, dtype=torch.float32)
    pred_labels = torch.zeros((n_slices, 512, 512), dtype=torch.int16)

    if amp_dtype == "fp16":
        autocast_dtype = torch.float16
    elif amp_dtype == "bf16":
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = None

    for start in range(0, len(ids), prompt_chunk_size):
        chunk_ids = ids[start : start + prompt_chunk_size]
        text = "[SEP]".join(str(text_prompts[str(i)]) for i in chunk_ids)
        input_tensor = {"image": imgs.unsqueeze(0), "text": [text]}

        with torch.inference_mode():
            if autocast_dtype is None:
                output = model(
                    input_tensor, mode="eval", slice_batch_size=slice_batch_size
                )
            else:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    output = model(
                        input_tensor, mode="eval", slice_batch_size=slice_batch_size
                    )

        mask_preds = output["predictions"]["pred_gmasks"]
        mask_preds = F.interpolate(
            mask_preds.float(),
            size=(512, 512),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        probs = postprocess(
            mask_preds,
            output["predictions"]["object_existence"],
            threshold=threshold,
            do_nms=False,
        ).detach().float().cpu()

        for local_idx, label_id in enumerate(chunk_ids):
            prob = probs[local_idx]
            update = prob > best_prob
            pred_labels[update] = int(label_id)
            best_prob[update] = prob[update]

        del input_tensor, output, mask_preds, probs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pred = process_output(pred_labels, pad_width, padded_size, valid_axis)
    gt = np.load(gt_path, allow_pickle=True)["gts"]
    metric = evaluate_segmentation(
        gt_npz=gt,
        seg_npz=pred,
        instance_label=int(text_prompts["instance_label"]),
        class_ids=ids,
    )
    return metric, pred


def count_prompts(img_path):
    prompts = np.load(img_path, allow_pickle=True)["text_prompts"].item()
    return len([k for k in prompts if k != "instance_label"])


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
    parser.add_argument("--datasets", default="", help="Comma-separated dataset prefixes to evaluate. Empty = all.")
    parser.add_argument("--file-list", default="", help="Optional text file with one .npz filename per line.")
    parser.add_argument("--prompt-chunk-size", type=int, default=0, help="0 = no prompt chunking; >0 splits multi-prompt cases.")
    parser.add_argument("--amp", choices=["", "fp16", "bf16"], default="", help="Optional autocast dtype for prompt-chunked inference.")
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

    datasets_filter = {d.strip() for d in args.datasets.split(",") if d.strip()}
    if args.file_list:
        with open(args.file_list, "r", encoding="utf-8") as f:
            filenames = sorted(
                line.strip() for line in f if line.strip() and line.strip().endswith(".npz")
            )
    else:
        filenames = sorted([f for f in os.listdir(args.img_dir) if f.endswith(".npz")])
    if datasets_filter:
        filenames = [f for f in filenames if dataset_name(f) in datasets_filter]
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
            if args.prompt_chunk_size > 0 and count_prompts(img_path) > args.prompt_chunk_size:
                metric, pred = evaluate_case_prompt_chunked(
                    model=model,
                    img_path=img_path,
                    gt_path=gt_path,
                    device=device,
                    slice_batch_size=args.slice_batch_size,
                    prompt_chunk_size=args.prompt_chunk_size,
                    threshold=args.threshold,
                    amp_dtype=args.amp,
                )
            else:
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
            row = {
                "file": filename,
                "dataset": dataset_name(filename),
                "seconds": round(elapsed, 3),
                **metric,
            }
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

        write_outputs(
            args.output_dir,
            rows,
            error_counts,
            error_examples,
            elapsed_sec=time.time() - start,
            args=args,
        )


if __name__ == "__main__":
    main()
