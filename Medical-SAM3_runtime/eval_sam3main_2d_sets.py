from __future__ import annotations

import json
import os
import sys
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

DATASETS = {
    "kvasir_seg_aliyun": {"prompt": "Polyp"},
    "isic2016_task1": {"prompt": "Skin Lesion"},
    "finding-lungs-in-ct-data_2d": {"prompt": "Lung"},
}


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


def load_binary_sample(dataset_name: str, sample: dict) -> tuple[np.ndarray, np.ndarray, str]:
    dataset_dir = DATA_ROOT / dataset_name
    image_path = resolve_image_path(dataset_dir, sample["image"])
    image = np.array(Image.open(image_path).convert("RGB"))
    gt_mask = np.load(dataset_dir / sample["imask"], allow_pickle=True)
    gt_mask = (np.squeeze(gt_mask) > 0).astype(np.uint8)
    sample_id = Path(sample["imask"]).stem
    return image, gt_mask, sample_id


def summarize(metrics: list[dict]) -> dict:
    if not metrics:
        return {}
    return {
        "dice": float(np.mean([m["dice"] for m in metrics])),
        "iou": float(np.mean([m["iou"] for m in metrics])),
        "n_samples": len(metrics),
    }


def evaluate_dataset(model, dataset_name: str) -> dict:
    dataset_dir = DATA_ROOT / dataset_name
    info = json.loads((dataset_dir / "dataset.json").read_text())
    prompt = DATASETS[dataset_name]["prompt"]
    samples = info.get("test", [])
    print(f"\n=== Evaluating {dataset_name} ===")
    print(f"prompt={prompt} n_test={len(samples)}")

    box_metrics = []
    text_metrics = []

    for idx, sample in enumerate(samples, start=1):
        image, gt_mask, sample_id = load_binary_sample(dataset_name, sample)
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
        box_metrics.append({"sample_id": sample_id, "dice": box_dice, "iou": box_iou})
        text_metrics.append({"sample_id": sample_id, "dice": text_dice, "iou": text_iou})

        if idx % 25 == 0 or idx == len(samples):
            print(
                f"{dataset_name}: {idx}/{len(samples)} "
                f"box_dice={np.mean([m['dice'] for m in box_metrics]):.4f} "
                f"text_dice={np.mean([m['dice'] for m in text_metrics]):.4f}"
            )

    result = {
        "dataset": dataset_name,
        "prompt": prompt,
        "box_prompt": summarize(box_metrics),
        "text_prompt": summarize(text_metrics),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    sys.path.insert(0, str(PROJECT_ROOT / "inference"))
    from sam3_inference import SAM3Model  # noqa: WPS433

    model = SAM3Model(device="cuda", checkpoint_path=str(CHECKPOINT))
    all_results = []
    for dataset_name in DATASETS:
        all_results.append(evaluate_dataset(model, dataset_name))

    output_dir = RUNTIME_ROOT / "eval_outputs" / "sam3main_2d_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "summary.json"
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f"saved_to={out_path}")


if __name__ == "__main__":
    main()
