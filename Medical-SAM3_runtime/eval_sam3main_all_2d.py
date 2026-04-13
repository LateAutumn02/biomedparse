from __future__ import annotations

import json
import os
import sys
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge")
PROJECT_ROOT = ROOT / "reproduction" / "Medical-SAM3"
RUNTIME_ROOT = ROOT / "Medical-SAM3_runtime"
CHECKPOINT = RUNTIME_ROOT / "checkpoints" / "checkpoint.pt"
DATA_ROOT = Path("/media/data2/wujingming/sam3-main/dataset")


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    pred_sum = pred.sum()
    gt_sum = gt.sum()
    union = np.logical_or(pred, gt).sum()
    dice = 1.0 if pred_sum == 0 and gt_sum == 0 else (2.0 * inter) / max(pred_sum + gt_sum, 1)
    iou = 1.0 if union == 0 else inter / union
    return float(dice), float(iou)


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def resize_mask(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    mask = np.squeeze(mask)
    out = Image.fromarray(mask.astype(np.uint8) * 255).resize((target_shape[1], target_shape[0]), Image.NEAREST)
    return (np.array(out) > 127).astype(np.uint8)


def resolve_image_path(dataset_dir: Path, rel_path: str) -> Path:
    direct = dataset_dir / rel_path
    if direct.exists():
        return direct
    basename = Path(rel_path).name
    matches = list((dataset_dir / "image").rglob(basename))
    if not matches:
        raise FileNotFoundError(f"image not found for {rel_path} under {dataset_dir}")
    return matches[0]


def decode_union_mask(label_npz_path: Path) -> np.ndarray:
    arr = np.load(label_npz_path, allow_pickle=True)
    indices = arr["indices"]
    indptr = arr["indptr"]
    shape = tuple(int(x) for x in arr["shape"])
    num_pixels = shape[1]
    flat = np.zeros(num_pixels, dtype=np.uint8)
    for row in range(len(indptr) - 1):
        start = int(indptr[row])
        end = int(indptr[row + 1])
        if end > start:
            flat[indices[start:end]] = 1

    label_name = label_npz_path.name
    dims_str = label_name.split(".(")[1].split(").npz")[0]
    dims = [int(part.strip()) for part in dims_str.split(",")]
    if len(dims) != 4:
        raise RuntimeError(f"Unexpected label dims in {label_name}: {dims}")
    _, height, width, _ = dims
    return flat.reshape(height, width)


def prettify_label(name: str) -> str:
    return name.replace("_", " ")


def build_prompt(labels: dict[str, str]) -> str:
    fg = [prettify_label(v) for k, v in sorted(labels.items(), key=lambda x: int(x[0])) if str(k) != "0"]
    if len(fg) == 1:
        return fg[0]
    if len(fg) <= 4:
        return ", ".join(fg)
    if "tumor" in " ".join(fg):
        return "all annotated tumors and anatomical structures"
    return "all annotated anatomical structures"


def summarize(metrics: list[dict]) -> dict:
    if not metrics:
        return {}
    return {
        "dice": float(np.mean([m["dice"] for m in metrics])),
        "iou": float(np.mean([m["iou"] for m in metrics])),
        "n_samples": len(metrics),
    }


def evaluate_dataset(model, dataset_dir: Path) -> dict:
    info = json.loads((dataset_dir / "dataset.json").read_text())
    dataset_name = dataset_dir.name
    labels = info.get("labels", {})
    prompt = build_prompt(labels)
    samples = info.get("test", [])

    print(f"\n=== Evaluating {dataset_name} ===")
    print(f"prompt={prompt}")
    print(f"n_test={len(samples)}")

    box_metrics = []
    text_metrics = []

    for idx, sample in enumerate(samples, start=1):
        image_path = resolve_image_path(dataset_dir, sample["image"])
        image = np.array(Image.open(image_path).convert("RGB"))
        gt_mask = decode_union_mask(dataset_dir / sample["label"])

        bbox = bbox_from_mask(gt_mask)
        if bbox is None:
            continue

        state = model.encode_image(image)

        pred_box = model.predict_box(state, bbox, gt_mask.shape)
        if pred_box is not None and pred_box.shape != gt_mask.shape:
            pred_box = resize_mask(pred_box, gt_mask.shape)
        if pred_box is None:
            pred_box = np.zeros_like(gt_mask)

        pred_text = model.predict_text(state, prompt)
        if pred_text is not None and pred_text.shape != gt_mask.shape:
            pred_text = resize_mask(pred_text, gt_mask.shape)
        if pred_text is None:
            pred_text = np.zeros_like(gt_mask)

        box_dice, box_iou = dice_iou(pred_box, gt_mask)
        text_dice, text_iou = dice_iou(pred_text, gt_mask)
        sample_id = Path(sample["image"]).stem
        box_metrics.append({"sample_id": sample_id, "dice": box_dice, "iou": box_iou})
        text_metrics.append({"sample_id": sample_id, "dice": text_dice, "iou": text_iou})

        if idx % 50 == 0 or idx == len(samples):
            print(
                f"{dataset_name}: {idx}/{len(samples)} "
                f"box_dice={np.mean([m['dice'] for m in box_metrics]):.4f} "
                f"text_dice={np.mean([m['dice'] for m in text_metrics]):.4f}"
            )

    result = {
        "dataset": dataset_name,
        "prompt": prompt,
        "labels": labels,
        "box_prompt": summarize(box_metrics),
        "text_prompt": summarize(text_metrics),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def write_report(results: list[dict], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "REPORT.md"

    lines = [
        "# Medical-SAM3 on sam3-main 2D Test Sets",
        "",
        "## Protocol",
        "",
        "- Model: Medical-SAM3 checkpoint at `Medical-SAM3_runtime/checkpoints/checkpoint.pt`",
        "- Device: GPU1",
        "- Data root: `/media/data2/wujingming/sam3-main/dataset`",
        "- Evaluation split: each dataset `dataset.json` `test` split",
        "- Ground truth protocol: decode `label/*.npz` sparse labels and merge all foreground classes into one binary mask",
        "- Box prompt protocol: bounding box derived from merged foreground mask",
        "- Text prompt protocol: single foreground label uses that label; multi-class datasets use a generic foreground prompt",
        "",
        "## Results",
        "",
        "| Dataset | Test Samples | Prompt | Box Dice | Box IoU | Text Dice | Text IoU |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]

    for r in results:
        box = r.get("box_prompt", {})
        text = r.get("text_prompt", {})
        lines.append(
            f"| {r['dataset']} | {box.get('n_samples', 0)} | {r['prompt']} | "
            f"{box.get('dice', 0):.4f} | {box.get('iou', 0):.4f} | "
            f"{text.get('dice', 0):.4f} | {text.get('iou', 0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This is a unified foreground-vs-background sweep across all `sam3-main/dataset` test sets.",
            "- For multi-class datasets, the report should be interpreted as slice-level foreground coverage performance, not per-class semantic segmentation performance.",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated dataset names")
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT / "inference"))
    from sam3_inference import SAM3Model  # noqa: WPS433

    dataset_dirs = sorted(p.parent for p in DATA_ROOT.glob("*/dataset.json"))
    if args.datasets:
        wanted = {x.strip() for x in args.datasets.split(",") if x.strip()}
        dataset_dirs = [p for p in dataset_dirs if p.name in wanted]
    model = SAM3Model(device="cuda", checkpoint_path=str(CHECKPOINT))

    results = []
    for dataset_dir in dataset_dirs:
        results.append(evaluate_dataset(model, dataset_dir))

        output_dir = RUNTIME_ROOT / "eval_outputs" / "sam3main_all_2d_eval"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(results, output_dir)

    output_dir = RUNTIME_ROOT / "eval_outputs" / "sam3main_all_2d_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    report_path = write_report(results, output_dir)
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved_summary={summary_path}")
    print(f"saved_report={report_path}")


if __name__ == "__main__":
    main()
