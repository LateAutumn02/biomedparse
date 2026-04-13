from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

# Compatibility shim for object arrays pickled under newer NumPy layouts.
sys.modules.setdefault("numpy._core", np.core)

ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge")
PROJECT_ROOT = ROOT / "reproduction" / "Medical-SAM3"
SAM3_ROOT = PROJECT_ROOT / "sam3"
RUNTIME_ROOT = ROOT / "Medical-SAM3_runtime"
CHECKPOINT = RUNTIME_ROOT / "checkpoints" / "checkpoint.pt"
IMG_DIR = ROOT / "dataset" / "3D_val_npz"
GT_DIR = ROOT / "dataset" / "3D_val_gt" / "3D_val_gt_text"
OUT_DIR = RUNTIME_ROOT / "eval_outputs" / "sam3main_3d_memory_eval"

if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

from sam3.model_builder import build_sam3_predictor  # noqa: E402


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


def compute_slice_mean_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    scores = []
    for pred_slice, gt_slice in zip(pred, gt):
        score, _ = dice_iou(pred_slice, gt_slice)
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.0


def build_prompt(text_prompts: dict[str, str]) -> str:
    ids = [int(k) for k in text_prompts.keys() if k != "instance_label"]
    ids.sort()
    if not ids:
        return "foreground anatomical structure"
    return ", ".join(text_prompts[str(i)] for i in ids)


def to_pil_frames(volume: np.ndarray) -> list[Image.Image]:
    frames = []
    for slice_2d in volume:
        rgb = np.repeat(slice_2d[..., None], 3, axis=-1)
        frames.append(Image.fromarray(rgb.astype(np.uint8), mode="RGB"))
    return frames


def bbox_xywh_norm(mask_2d: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask_2d > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    h, w = mask_2d.shape
    x0 = int(xs.min())
    y0 = int(ys.min())
    x1 = int(xs.max())
    y1 = int(ys.max())
    bw = max(x1 - x0, 1)
    bh = max(y1 - y0, 1)
    return [x0 / w, y0 / h, bw / w, bh / h]


def choose_seed_frame(gt_volume: np.ndarray) -> int:
    areas = gt_volume.reshape(gt_volume.shape[0], -1).sum(axis=1)
    if np.all(areas == 0):
        return gt_volume.shape[0] // 2
    return int(np.argmax(areas))


def load_predictor(device_id: int) -> object:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

    predictor = build_sam3_predictor(
        checkpoint_path=str(CHECKPOINT),
        version="sam3",
        compile=False,
        warm_up=False,
        use_fa3=False,
        use_rope_real=False,
        strict_state_dict_loading=False,
        async_loading_frames=False,
        gpus_to_use=[device_id],
    )
    return predictor


def collect_union_masks(outputs: dict) -> np.ndarray | None:
    binary_masks = outputs.get("out_binary_masks")
    if binary_masks is None:
        return None
    if isinstance(binary_masks, torch.Tensor):
        binary_masks = binary_masks.cpu().numpy()
    if binary_masks.size == 0:
        return None
    if binary_masks.ndim == 4:
        binary_masks = binary_masks[:, 0]
    union_mask = np.any(binary_masks > 0, axis=0)
    return union_mask.astype(np.uint8)


def flexible_load_checkpoint(predictor: object) -> None:
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict) else ckpt
    sample_key = next(iter(state_dict.keys()), "")

    if sample_key.startswith("detector.") or sample_key.startswith("tracker."):
        load_state = state_dict
    else:
        load_state = {f"detector.{k}": v for k, v in state_dict.items()}

    missing, unexpected = predictor.model.load_state_dict(load_state, strict=False)
    print(f"checkpoint_reload missing={len(missing)} unexpected={len(unexpected)}")


def evaluate_case(predictor: object, case_name: str) -> dict:
    img_npz = np.load(IMG_DIR / case_name, allow_pickle=True)
    gt_npz = np.load(GT_DIR / case_name, allow_pickle=True)

    volume = img_npz["imgs"]
    gt_volume = (gt_npz["gts"] > 0).astype(np.uint8)
    text_prompt = build_prompt(img_npz["text_prompts"].item())

    frames = to_pil_frames(volume)
    seed_frame = choose_seed_frame(gt_volume)
    seed_box = bbox_xywh_norm(gt_volume[seed_frame])
    if seed_box is None:
        raise RuntimeError(f"No foreground found in seed frame for {case_name}")

    response = predictor.handle_request({"type": "start_session", "resource_path": frames})
    session_id = response["session_id"]

    add_response = predictor.handle_request(
        {
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": seed_frame,
            "text": text_prompt,
            "bounding_boxes": [seed_box],
            "bounding_box_labels": [1],
        }
    )

    pred_volume = np.zeros_like(gt_volume, dtype=np.uint8)
    seed_outputs = add_response.get("outputs", {})
    seed_mask = collect_union_masks(seed_outputs)
    if seed_mask is not None:
        pred_volume[seed_frame] = seed_mask

    for response in predictor.handle_stream_request(
        {
            "type": "propagate_in_video",
            "session_id": session_id,
            "start_frame_index": seed_frame,
            "propagation_direction": "both",
            "max_frame_num_to_track": int(gt_volume.shape[0]),
        }
    ):
        frame_idx = response.get("frame_index")
        outputs = response.get("outputs", {})
        frame_mask = collect_union_masks(outputs)
        if frame_idx is not None and frame_mask is not None:
            pred_volume[frame_idx] = frame_mask

    predictor.handle_request({"type": "close_session", "session_id": session_id})

    dice, iou = dice_iou(pred_volume, gt_volume)
    slice_mean_dice = compute_slice_mean_dice(pred_volume, gt_volume)

    case_out_dir = OUT_DIR / Path(case_name).stem
    case_out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(case_out_dir / "prediction.npz", segs=pred_volume)

    result = {
        "case": case_name,
        "prompt": text_prompt,
        "seed_frame": seed_frame,
        "num_frames": int(volume.shape[0]),
        "dice": dice,
        "iou": iou,
        "slice_mean_dice": slice_mean_dice,
    }
    (case_out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=str, default="CT_LungMasks_LUNG1-040.npz")
    parser.add_argument("--device-id", type=int, default=0, help="Visible CUDA device index")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictor = load_predictor(device_id=args.device_id)
    flexible_load_checkpoint(predictor)
    result = evaluate_case(predictor, args.case)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
