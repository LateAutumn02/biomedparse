import argparse
import os

import numpy as np
from PIL import Image, ImageDraw


def normalize_to_rgb(img2d):
    arr = img2d.astype(np.float32)
    arr -= arr.min()
    denom = arr.max()
    if denom > 0:
        arr /= denom
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return np.stack([arr, arr, arr], axis=-1)


def blend_overlay(base_rgb, gt_mask, pred_mask):
    out = base_rgb.astype(np.float32).copy()
    gt = gt_mask > 0
    pred = pred_mask > 0
    overlap = gt & pred
    gt_only = gt & ~pred
    pred_only = pred & ~gt

    # GT green, prediction red, overlap yellow
    out[gt_only] = 0.5 * out[gt_only] + 0.5 * np.array([40, 220, 80], dtype=np.float32)
    out[pred_only] = 0.5 * out[pred_only] + 0.5 * np.array([240, 70, 50], dtype=np.float32)
    out[overlap] = 0.35 * out[overlap] + 0.65 * np.array([255, 210, 40], dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def pick_slices(gt, num_slices):
    areas = (gt > 0).reshape(gt.shape[0], -1).sum(axis=1)
    nonzero = np.where(areas > 0)[0]
    if len(nonzero) == 0:
        return np.linspace(0, gt.shape[0] - 1, num=min(num_slices, gt.shape[0]), dtype=int)
    if len(nonzero) <= num_slices:
        return nonzero
    positions = np.linspace(0, len(nonzero) - 1, num=num_slices, dtype=int)
    return nonzero[positions]


def make_panel(image, gt, pred, slice_idx):
    rgb = normalize_to_rgb(image[slice_idx])
    overlay = blend_overlay(rgb, gt[slice_idx], pred[slice_idx])

    canvas = Image.new("RGB", (rgb.shape[1] * 2, rgb.shape[0] + 28), "white")
    left = Image.fromarray(rgb)
    right = Image.fromarray(overlay)
    canvas.paste(left, (0, 28))
    canvas.paste(right, (rgb.shape[1], 28))

    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"slice {slice_idx}", fill=(0, 0, 0))
    draw.text((8, 14), "left: image", fill=(0, 0, 0))
    draw.text((rgb.shape[1] + 8, 14), "right: GT green, Pred red, overlap yellow", fill=(0, 0, 0))
    return canvas


def save_montage(image, gt, pred, out_png, num_slices):
    slice_ids = pick_slices(gt, num_slices)
    panels = [make_panel(image, gt, pred, int(idx)) for idx in slice_ids]

    panel_w, panel_h = panels[0].size
    montage = Image.new("RGB", (panel_w, panel_h * len(panels)), "white")
    for i, panel in enumerate(panels):
        montage.paste(panel, (0, i * panel_h))
    montage.save(out_png)
    return slice_ids.tolist()


def save_gif(image, gt, pred, out_gif, max_frames):
    areas = (gt > 0).reshape(gt.shape[0], -1).sum(axis=1)
    candidate = np.where(areas > 0)[0]
    if len(candidate) == 0:
        candidate = np.arange(gt.shape[0])
    if len(candidate) > max_frames:
        pos = np.linspace(0, len(candidate) - 1, num=max_frames, dtype=int)
        candidate = candidate[pos]

    frames = []
    for idx in candidate:
        rgb = normalize_to_rgb(image[int(idx)])
        overlay = blend_overlay(rgb, gt[int(idx)], pred[int(idx)])
        frame = Image.fromarray(overlay)
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 88, 18), fill=(255, 255, 255))
        draw.text((4, 4), f"slice {int(idx)}", fill=(0, 0, 0))
        frames.append(frame)

    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=180,
        loop=0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-slices", type=int, default=6)
    parser.add_argument("--max-gif-frames", type=int, default=24)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    image = np.load(args.img, allow_pickle=True)["imgs"]
    gt = np.load(args.gt, allow_pickle=True)["gts"]
    pred = np.load(args.pred, allow_pickle=True)["segs"]

    stem = os.path.splitext(os.path.basename(args.img))[0]
    png_path = os.path.join(args.out_dir, f"{stem}_montage.png")
    gif_path = os.path.join(args.out_dir, f"{stem}_overlay.gif")

    slice_ids = save_montage(image, gt, pred, png_path, args.num_slices)
    save_gif(image, gt, pred, gif_path, args.max_gif_frames)

    print(f"saved montage: {png_path}")
    print(f"saved gif: {gif_path}")
    print(f"slices: {slice_ids}")


if __name__ == "__main__":
    main()
