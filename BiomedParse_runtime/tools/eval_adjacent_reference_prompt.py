"""Compare text-only and previous-slice reference prompting on one 3D case."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "BiomedParse_runtime/tools"))

from train_reference_prompt_ct_lungs import build_model  # noqa: E402


DEFAULT_IMAGE = (
    WORKSPACE
    / "dataset/3D_val_npz/MR_heart-ACDC_ACDC_patient091_frame01_myo.npz"
)
DEFAULT_GT = (
    WORKSPACE
    / "dataset/3D_val_gt/3D_val_gt_text/"
    "MR_heart-ACDC_ACDC_patient091_frame01_myo.npz"
)
DEFAULT_CHECKPOINT = (
    WORKSPACE
    / "BiomedParse_runtime/train_outputs/"
    "reference_prompt_acdc_smoke_gpu1_256_s2_20/best.pt"
)
DEFAULT_OUTPUT = (
    WORKSPACE / "BiomedParse_runtime/eval_outputs/adjacent_reference_acdc"
)


def resize_slice(array: np.ndarray, size: int, mask: bool = False) -> torch.Tensor:
    tensor = torch.from_numpy(array).float()[None, None]
    tensor = F.interpolate(
        tensor,
        size=(size, size),
        mode="nearest" if mask else "bilinear",
        align_corners=None if mask else False,
    )
    return tensor[0, 0]


def pack_query(volume: np.ndarray, center: int, size: int) -> torch.Tensor:
    indices = [max(0, center - 1), center, min(len(volume) - 1, center + 1)]
    return torch.stack([resize_slice(volume[index], size) for index in indices])


def predict_center(
    model,
    query: torch.Tensor,
    prompt: str,
    device: torch.device,
    reference_image: torch.Tensor | None = None,
    reference_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    inputs = {"image": query.unsqueeze(0).to(device), "text": [prompt]}
    if reference_image is not None:
        inputs["reference_image"] = (
            reference_image[None, None].expand(1, 3, -1, -1).to(device)
        )
        inputs["reference_mask"] = reference_mask[None, None].to(device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        logits = model(inputs, mode="eval", slice_batch_size=1)[
            "predictions"
        ]["pred_gmasks"][0, 1]
    return logits.float().cpu()


def dice(mask: torch.Tensor, target: torch.Tensor) -> float:
    mask = mask.bool()
    target = target.bool()
    denominator = mask.sum() + target.sum()
    return float((2 * (mask & target).sum() + 1e-6) / (denominator + 1e-6))


def resize_logits(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if logits.shape == size:
        return logits
    return F.interpolate(
        logits[None, None],
        size=size,
        mode="bilinear",
        align_corners=False,
    )[0, 0]


def overlay(ax, image, mask, color, title):
    ax.imshow(image, cmap="gray")
    colored = np.zeros((*mask.shape, 4), dtype=np.float32)
    colored[..., :3] = color
    colored[..., 3] = mask.astype(np.float32) * 0.45
    ax.imshow(colored)
    ax.set_title(title)
    ax.axis("off")


def visualize(
    output_path: Path,
    query_image: np.ndarray,
    reference_image: np.ndarray,
    reference_mask: np.ndarray,
    target: np.ndarray,
    text_mask: np.ndarray,
    reference_prediction: np.ndarray,
    row: dict,
):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    overlay(
        axes[0, 0],
        reference_image,
        reference_mask,
        (0.1, 0.7, 1.0),
        f"Reference: slice {row['reference_slice']} + GT",
    )
    overlay(
        axes[0, 1],
        query_image,
        target,
        (0.2, 1.0, 0.2),
        f"Query GT: slice {row['query_slice']}",
    )
    axes[0, 2].imshow(query_image, cmap="gray")
    axes[0, 2].set_title("Query image")
    axes[0, 2].axis("off")

    overlay(
        axes[1, 0],
        query_image,
        text_mask,
        (1.0, 0.2, 0.2),
        f"Text only, Dice={row['text_only_dice']:.3f}",
    )
    overlay(
        axes[1, 1],
        query_image,
        reference_prediction,
        (0.1, 0.7, 1.0),
        f"With reference, Dice={row['reference_dice']:.3f}",
    )
    difference = reference_prediction.astype(np.int8) - text_mask.astype(np.int8)
    axes[1, 2].imshow(query_image, cmap="gray")
    added = np.zeros((*difference.shape, 4), dtype=np.float32)
    added[difference > 0] = (0.1, 0.8, 1.0, 0.65)
    added[difference < 0] = (1.0, 0.2, 0.2, 0.65)
    axes[1, 2].imshow(added)
    axes[1, 2].set_title("Prediction change: blue added, red removed")
    axes[1, 2].axis("off")

    fig.suptitle(
        f"{row['prompt']} | gain {row['dice_gain']:+.3f}",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--gt", default=str(DEFAULT_GT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--class-id", type=int, default=2)
    parser.add_argument("--prompt", default="Myocardium visualization in chest MR scans")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.image, allow_pickle=True) as data:
        images = data["imgs"].astype(np.float32)
    with np.load(args.gt) as data:
        labels = data["gts"]
    targets = labels == args.class_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_args = checkpoint["args"]
    model = build_model(
        WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt",
        checkpoint_args["adapter_rank"],
        checkpoint_args["adapter_scale"],
        train_decoder_adapters=not checkpoint_args["no_decoder_adapters"],
    )
    missing, unexpected = model.load_state_dict(
        checkpoint["trainable_state_dict"], strict=False
    )
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    model.eval().to(device)

    rows = []
    predictions = {}
    for center in range(1, len(images)):
        if not targets[center].any() or not targets[center - 1].any():
            continue
        query = pack_query(images, center, args.image_size)
        target = resize_slice(
            targets[center].astype(np.float32), args.image_size, mask=True
        ).bool()
        reference_image = resize_slice(images[center - 1], args.image_size)
        reference_mask = resize_slice(
            targets[center - 1].astype(np.float32), args.image_size, mask=True
        )
        text_logits = predict_center(model, query, args.prompt, device)
        reference_logits = predict_center(
            model,
            query,
            args.prompt,
            device,
            reference_image,
            reference_mask,
        )
        text_logits = resize_logits(text_logits, tuple(target.shape))
        reference_logits = resize_logits(reference_logits, tuple(target.shape))
        text_mask = text_logits.sigmoid() > args.threshold
        reference_prediction = reference_logits.sigmoid() > args.threshold
        text_dice = dice(text_mask, target)
        reference_dice = dice(reference_prediction, target)
        row = {
            "query_slice": center,
            "reference_slice": center - 1,
            "prompt": args.prompt,
            "text_only_dice": text_dice,
            "reference_dice": reference_dice,
            "dice_gain": reference_dice - text_dice,
            "target_pixels": int(target.sum()),
            "text_pixels": int(text_mask.sum()),
            "reference_pixels": int(reference_prediction.sum()),
        }
        rows.append(row)
        predictions[center] = (target, text_mask, reference_prediction)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    if not rows:
        raise RuntimeError("No adjacent positive slice pairs found")
    summary = {
        "image": str(Path(args.image).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "num_pairs": len(rows),
        "mean_text_only_dice": float(np.mean([r["text_only_dice"] for r in rows])),
        "mean_reference_dice": float(np.mean([r["reference_dice"] for r in rows])),
        "mean_dice_gain": float(np.mean([r["dice_gain"] for r in rows])),
        "improved_pairs": sum(r["dice_gain"] > 0 for r in rows),
        "degraded_pairs": sum(r["dice_gain"] < 0 for r in rows),
        "checkpoint_missing_keys": len(missing),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "slices": rows}, f, ensure_ascii=False, indent=2)

    selections = {
        "best_gain_comparison.png": max(rows, key=lambda row: row["dice_gain"]),
        "representative_dice_0.7_comparison.png": min(
            rows, key=lambda row: abs(row["text_only_dice"] - 0.7)
        ),
    }
    for filename, selected in selections.items():
        center = selected["query_slice"]
        target, text_mask, reference_prediction = predictions[center]
        visualize(
            output_dir / filename,
            resize_slice(images[center], args.image_size).numpy(),
            resize_slice(images[center - 1], args.image_size).numpy(),
            resize_slice(
                targets[center - 1].astype(np.float32),
                args.image_size,
                mask=True,
            ).numpy().astype(bool),
            target.numpy(),
            text_mask.numpy(),
            reference_prediction.numpy(),
            selected,
        )

    slices = [row["query_slice"] for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        slices,
        [row["text_only_dice"] for row in rows],
        marker="o",
        label="Text only",
    )
    ax.plot(
        slices,
        [row["reference_dice"] for row in rows],
        marker="o",
        label="Previous slice + GT reference",
    )
    ax.set_xlabel("Query slice")
    ax.set_ylabel("Dice")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(f"Mean Dice gain: {summary['mean_dice_gain']:+.3f}")
    fig.tight_layout()
    fig.savefig(output_dir / "slice_dice_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
