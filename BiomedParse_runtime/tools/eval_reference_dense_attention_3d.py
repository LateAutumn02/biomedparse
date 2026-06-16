"""Paired full-volume Dice and lesion-F1 evaluation for reference attention."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment


WORKSPACE = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from reference_vector_index import SliceVectorIndex  # noqa: E402
from train_reference_dense_attention_brats import (  # noqa: E402
    BIO_ROOT,
    PROFILES,
    build_model,
    forward_slice,
    load_reference,
    pack_25d,
    retrieval_vector,
    square_resize,
)


def restore_volume(mask: torch.Tensor, original_shape: tuple[int, int, int]):
    depth, height, width = original_shape
    square = max(height, width)
    restored = F.interpolate(
        mask.unsqueeze(1).float(),
        size=(square, square),
        mode="nearest",
    ).squeeze(1)
    if height > width:
        left = (height - width) // 2
        restored = restored[:, :, left : left + width]
    elif width > height:
        top = (width - height) // 2
        restored = restored[:, top : top + height, :]
    if restored.shape != (depth, height, width):
        raise ValueError(
            f"Restored shape {tuple(restored.shape)} != {original_shape}"
        )
    return restored.cpu().numpy().astype(bool)


def volume_dice(target: np.ndarray, prediction: np.ndarray):
    intersection = np.logical_and(target, prediction).sum()
    denominator = target.sum() + prediction.sum()
    return float((2.0 * intersection + 1e-6) / (denominator + 1e-6))


def lesion_f1(target: np.ndarray, prediction: np.ndarray, iou_threshold=0.5):
    target_instances, target_count = label(target)
    pred_instances, pred_count = label(prediction)
    if target_count == 0 and pred_count == 0:
        return 1.0, 0, 0, 0
    if target_count == 0:
        return 0.0, 0, int(pred_count), 0
    if pred_count == 0:
        return 0.0, 0, 0, int(target_count)

    overlap = np.zeros((target_count, pred_count), dtype=np.int64)
    target_sizes = np.bincount(target_instances.ravel())[1:]
    pred_sizes = np.bincount(pred_instances.ravel())[1:]
    foreground = (target_instances > 0) & (pred_instances > 0)
    target_ids = target_instances[foreground] - 1
    pred_ids = pred_instances[foreground] - 1
    np.add.at(overlap, (target_ids, pred_ids), 1)
    union = (
        target_sizes[:, None] + pred_sizes[None, :] - overlap
    ).clip(min=1)
    iou = overlap / union
    rows, columns = linear_sum_assignment(-iou)
    tp = int((iou[rows, columns] >= iou_threshold).sum())
    fp = int(pred_count - tp)
    fn = int(target_count - tp)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return float(f1), tp, fp, fn


def load_fusion_checkpoint(model, checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint["trainable_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [
        key for key in unexpected
        if not key.startswith("reference_prompt_encoder.")
    ]
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    return missing


def checkpoint_model_options(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", checkpoint.get("args", {}))
    variant = config.get("variant", "")
    return {
        "use_gate": variant in ("b", "c"),
        "train_decoder_adapters": variant == "c",
        "adapter_rank": int(config.get("adapter_rank", 8)),
        "train_full_segmentation_head": variant == "full",
        "reference_output_init_std": float(
            config.get("reference_output_init_std", 0.0)
        ),
        "reference_feature_ratio": float(
            config.get("reference_feature_ratio", 0.0)
        ),
    }


def reference_for_slice(
    model,
    index,
    image,
    center,
    class_id,
    image_size,
    device,
    cache,
):
    vector = retrieval_vector(model, image, center, device)
    results = index.search(vector, class_id=class_id, top_k=1)
    if not results:
        return None
    result = results[0]
    key = (result["file"], result["slice_id"], class_id, image_size)
    if key not in cache:
        cache[key] = load_reference(result, class_id, image_size)
    reference_image, reference_mask = cache[key]
    return reference_image, reference_mask, result


def retrieval_vectors(model, image: np.ndarray, device, batch_size=16):
    packed = square_resize(
        np.stack([pack_25d(image, z) for z in range(len(image))]).reshape(
            -1, image.shape[-2], image.shape[-1]
        ),
        224,
        False,
    ).reshape(len(image), 3, 224, 224)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(packed), batch_size):
            batch = packed[start : start + batch_size].to(device)
            batch = (batch - model.pixel_mean.mean()) / model.pixel_std.mean()
            feature = model.backbone(batch)["res5"].mean(dim=(2, 3))
            vectors.append(F.normalize(feature.float(), dim=1).cpu())
    return torch.cat(vectors).numpy()


def batch_search(index, query_vectors: np.ndarray, class_id: int):
    if int(class_id) <= 0:
        return [None] * len(query_vectors)
    word = int(class_id) // 64
    bit = np.uint64(1) << np.uint64(int(class_id) % 64)
    candidate_ids = np.flatnonzero(
        (index.label_words[:, word] & bit) != 0
    )
    if not len(candidate_ids):
        return [None] * len(query_vectors)
    candidates = np.asarray(
        index.vectors[candidate_ids], dtype=np.float32
    )
    scores = np.asarray(query_vectors, dtype=np.float32) @ candidates.T
    best = candidate_ids[np.argmax(scores, axis=1)]
    results = []
    for row_id in best:
        row_id = int(row_id)
        file_id = int(index.file_ids[row_id])
        results.append(
            {
                "file": index.files[file_id],
                "slice_id": int(index.slice_ids[row_id]),
                "row_id": row_id,
            }
        )
    return results


def evaluate_case(
    model,
    index,
    image_path,
    gt_path,
    profile,
    image_size,
    threshold,
    device,
    inference_batch_size,
):
    with np.load(image_path, allow_pickle=True) as data:
        image = data["imgs"]
        prompts = data["text_prompts"].item()
    with np.load(gt_path) as data:
        labels = data["gts"]
    class_id = int(profile.get("val_class_id", profile["class_id"]))
    reference_class_id = int(profile.get("reference_class_id", class_id))
    wrong_class_id = int(profile["wrong_class_id"])
    prompt = prompts[str(class_id)]
    target = labels == class_id
    cache = {}
    query_vectors = retrieval_vectors(model, image, device)
    correct_results = batch_search(index, query_vectors, reference_class_id)
    wrong_results = batch_search(index, query_vectors, wrong_class_id)
    with torch.inference_mode():
        prompt_features = model.sem_seg_head.encode_prompts(
            [prompt], eval=True
        )
    queries = []
    correct_images = []
    correct_masks = []
    wrong_images = []
    wrong_masks = []
    for center in range(image.shape[0]):
        queries.append(
            square_resize(
                pack_25d(image, center).astype(np.float32),
                image_size,
                False,
            ).clamp(0, 255).to(torch.uint8)
        )
        for result, result_class, image_list, mask_list in (
            (
                correct_results[center],
                reference_class_id,
                correct_images,
                correct_masks,
            ),
            (
                wrong_results[center],
                wrong_class_id,
                wrong_images,
                wrong_masks,
            ),
        ):
            if result is None:
                image_list.append(torch.zeros(3, image_size, image_size))
                mask_list.append(torch.zeros(1, image_size, image_size))
                continue
            key = (
                result["file"],
                result["slice_id"],
                result_class,
                image_size,
            )
            if key not in cache:
                cache[key] = load_reference(
                    result, result_class, image_size
                )
            image_list.append(cache[key][0])
            mask_list.append(cache[key][1])

    query_tensor = torch.stack(queries)
    references = {
        "text_only": (None, None),
        "correct_reference": (
            torch.stack(correct_images),
            torch.stack(correct_masks),
        ),
        "wrong_reference": (
            torch.stack(wrong_images),
            torch.stack(wrong_masks),
        ),
    }
    condition_masks = {condition: [] for condition in references}
    with torch.inference_mode():
        for condition, (reference_images, reference_masks) in references.items():
            for start in range(0, len(query_tensor), inference_batch_size):
                end = min(start + inference_batch_size, len(query_tensor))
                reference_image = (
                    reference_images[start:end].to(device)
                    if reference_images is not None
                    else None
                )
                reference_mask = (
                    reference_masks[start:end].to(device)
                    if reference_masks is not None
                    else None
                )
                logits, existence = forward_slice(
                    model,
                    query_tensor[start:end].to(device),
                    [prompt] * (end - start),
                    reference_image,
                    reference_mask,
                    prompt_features=None,
                    return_existence=True,
                )
                probability = F.interpolate(
                    logits,
                    size=(image_size, image_size),
                    mode="bilinear",
                    align_corners=False,
                ).sigmoid()
                present = existence.sigmoid() > threshold
                condition_masks[condition].extend(
                    (
                        (probability[:, 0] > threshold)
                        & present[:, None, None]
                    ).cpu()
                )

    rows = []
    for condition, slices in condition_masks.items():
        prediction = restore_volume(torch.stack(slices), labels.shape)
        dice = volume_dice(target, prediction)
        f1, tp, fp, fn = lesion_f1(target, prediction)
        rows.append(
            {
                "file": image_path.name,
                "condition": condition,
                "dice": dice,
                "lesion_f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--reference-grid", type=int, default=4)
    parser.add_argument("--inference-batch-size", type=int, default=12)
    args = parser.parse_args()

    profile = PROFILES[args.profile]
    device = torch.device(args.device)
    model_options = checkpoint_model_options(Path(args.checkpoint))
    model = build_model(
        WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt",
        args.hidden_dim,
        args.attention_heads,
        args.reference_grid,
        **model_options,
    )
    load_fusion_checkpoint(model, Path(args.checkpoint))
    model.eval().to(device)
    index = SliceVectorIndex(profile["index_dir"])

    files = sorted(
        (WORKSPACE / "dataset/3D_val_npz").glob(profile["val_pattern"])
    )
    if args.max_cases > 0:
        files = files[: args.max_cases]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_index, image_path in enumerate(files, start=1):
        gt_path = (
            WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text" / image_path.name
        )
        if not gt_path.exists():
            continue
        case_rows = evaluate_case(
            model,
            index,
            image_path,
            gt_path,
            profile,
            args.image_size,
            args.threshold,
            device,
            args.inference_batch_size,
        )
        rows.extend(case_rows)
        with output.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
        print(
            json.dumps(
                {
                    "done": case_index,
                    "total": len(files),
                    "file": image_path.name,
                }
            ),
            flush=True,
        )

    summary = {}
    for condition in ("text_only", "correct_reference", "wrong_reference"):
        selected = [row for row in rows if row["condition"] == condition]
        summary[condition] = {
            "dice": float(np.mean([row["dice"] for row in selected])),
            "lesion_f1": float(
                np.mean([row["lesion_f1"] for row in selected])
            ),
            "cases": len(selected),
        }
    summary["reference_gain"] = {
        "dice": (
            summary["correct_reference"]["dice"]
            - summary["text_only"]["dice"]
        ),
        "lesion_f1": (
            summary["correct_reference"]["lesion_f1"]
            - summary["text_only"]["lesion_f1"]
        ),
    }
    with output.with_suffix(".summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
