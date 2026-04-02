import argparse
import json
import math
import os

import numpy as np
import torch

from eval_cvpr25_direct import DEFAULT_CKPT, DEFAULT_GT_DIR, DEFAULT_IMG_DIR, evaluate_case, load_model
from visualize_cvpr25_case import save_gif, save_montage


def load_groups(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = data["per_case"]
    semantic = [r for r in rows if not (isinstance(r["DSC"], float) and math.isnan(r["DSC"]))]
    instance = [r for r in rows if not (isinstance(r["F1"], float) and math.isnan(r["F1"]))]

    groups = {
        "semantic_best": sorted(semantic, key=lambda r: (r["DSC"], r["file"]), reverse=True)[:5],
        "semantic_worst": sorted(semantic, key=lambda r: (r["DSC"], r["file"]))[:5],
        "instance_best": sorted(instance, key=lambda r: (r["F1"], r["DSC_TP"], r["file"]), reverse=True)[:5],
        "instance_worst": sorted(instance, key=lambda r: (r["F1"], r["DSC_TP"], r["file"]))[:5],
    }
    return groups


def save_case_outputs(image, gt, pred, out_dir, stem, num_slices, max_gif_frames):
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{stem}_montage.png")
    gif_path = os.path.join(out_dir, f"{stem}_overlay.gif")
    pred_path = os.path.join(out_dir, f"{stem}_pred.npz")
    np.savez_compressed(pred_path, segs=pred)
    slice_ids = save_montage(image, gt, pred, png_path, num_slices)
    save_gif(image, gt, pred, gif_path, max_gif_frames)
    return pred_path, png_path, gif_path, slice_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--img-dir", default=DEFAULT_IMG_DIR)
    parser.add_argument("--gt-dir", default=DEFAULT_GT_DIR)
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--config-name", default="biomedparse_3D")
    parser.add_argument("--slice-batch-size", type=int, default=4)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-slices", type=int, default=6)
    parser.add_argument("--max-gif-frames", type=int, default=24)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, args.config_name).to(device)

    groups = load_groups(args.metrics)
    summary = {}

    for group_name, rows in groups.items():
        group_dir = os.path.join(args.out_dir, group_name)
        os.makedirs(group_dir, exist_ok=True)
        summary[group_name] = []
        for row in rows:
            filename = row["file"]
            img_path = os.path.join(args.img_dir, filename)
            gt_path = os.path.join(args.gt_dir, filename)
            metric, pred = evaluate_case(
                model=model,
                img_path=img_path,
                gt_path=gt_path,
                device=device,
                slice_batch_size=args.slice_batch_size,
            )
            image = np.load(img_path, allow_pickle=True)["imgs"]
            gt = np.load(gt_path, allow_pickle=True)["gts"]
            stem = os.path.splitext(filename)[0]
            pred_path, png_path, gif_path, slice_ids = save_case_outputs(
                image=image,
                gt=gt,
                pred=pred,
                out_dir=group_dir,
                stem=stem,
                num_slices=args.num_slices,
                max_gif_frames=args.max_gif_frames,
            )
            entry = {
                "file": filename,
                "DSC": metric["DSC"],
                "F1": metric["F1"],
                "DSC_TP": metric["DSC_TP"],
                "pred": pred_path,
                "montage": png_path,
                "gif": gif_path,
                "slices": slice_ids,
            }
            summary[group_name].append(entry)
            print(json.dumps({"group": group_name, "file": filename, **metric}, ensure_ascii=True), flush=True)

    summary_path = os.path.join(args.out_dir, "selected_cases_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)
    print(f"saved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
