#!/usr/bin/env python3
"""Patch-level 2D lesion detector for improving lesion-level F1.

This is intentionally not a BiomedParse adapter. It learns small lesion
candidate masks from cropped lesion-centered patches, then reconstructs a full
volume probability map with sliding-window inference.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

WORKSPACE = Path(__file__).resolve().parents[1]
BIO_ROOT = WORKSPACE / "BiomedParse"
sys.path.insert(0, str(BIO_ROOT))

from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402


DATASETS = {
    "ct_lung": {
        "train_dirs": ["dataset/3D_train_npz_all/CT/CT_LungLesion"],
        "val_prefixes": ["CT_LungLesions_"],
    },
    "ct_lnq": {
        "train_dirs": ["dataset/3D_train_npz_all/CT/CT_LymphNode"],
        "val_prefixes": ["CT_LNQ_"],
    },
    "mr_wmh": {
        "train_dirs": ["dataset/3D_train_npz_all/MRI/MR_WMH_FLAIR", "dataset/3D_train_npz_all/MRI/MR_WMH_T1"],
        "val_prefixes": ["MR_WMH_"],
    },
    "mr_wmh_flair": {
        "train_dirs": ["dataset/3D_train_npz_all/MRI/MR_WMH_FLAIR"],
        "val_prefixes": ["MR_WMH_FLAIR_"],
    },
}


def norm_image(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    return np.clip(img, 0.0, 1.0)


def crop_with_pad(arr: np.ndarray, z: int, cy: int, cx: int, crop: int) -> np.ndarray:
    h, w = arr.shape[-2:]
    y0 = cy - crop // 2
    x0 = cx - crop // 2
    y1 = y0 + crop
    x1 = x0 + crop
    py0 = max(0, -y0)
    px0 = max(0, -x0)
    py1 = max(0, y1 - h)
    px1 = max(0, x1 - w)
    sl = arr[z, max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if py0 or px0 or py1 or px1:
        sl = np.pad(sl, ((py0, py1), (px0, px1)), constant_values=0)
    return sl


def bbox_center(mask2d: np.ndarray, rng: random.Random, jitter: int):
    ys, xs = np.where(mask2d > 0)
    y = int((ys.min() + ys.max()) // 2)
    x = int((xs.min() + xs.max()) // 2)
    if jitter > 0:
        y += rng.randint(-jitter, jitter)
        x += rng.randint(-jitter, jitter)
    return y, x


def context_crop(arr: np.ndarray, z: int, cy: int, cx: int, crop: int, context_slices: int) -> np.ndarray:
    radius = context_slices // 2
    slices = []
    for offset in range(-radius, radius + 1):
        zi = min(max(z + offset, 0), arr.shape[0] - 1)
        slices.append(crop_with_pad(arr, zi, cy, cx, crop))
    return np.stack(slices, axis=0)


class PatchDataset(Dataset):
    def __init__(
        self,
        files: list[Path],
        crop: int,
        steps: int,
        pos_ratio: float,
        jitter: int,
        context_slices: int,
        seed: int,
    ):
        self.files = files
        self.crop = crop
        self.steps = steps
        self.pos_ratio = pos_ratio
        self.jitter = jitter
        self.context_slices = context_slices
        self.rng = random.Random(seed)
        self.pos_slices: dict[Path, np.ndarray] = {}
        for p in self.files:
            try:
                gt = np.load(p, allow_pickle=True)["gts"]
                pos = np.where(gt.reshape(gt.shape[0], -1).sum(axis=1) > 0)[0]
                if len(pos):
                    self.pos_slices[p] = pos
            except Exception:
                continue
        self.pos_files = list(self.pos_slices)

    def __len__(self):
        return self.steps

    def __getitem__(self, idx):
        use_pos = bool(self.pos_files) and self.rng.random() < self.pos_ratio
        p = self.rng.choice(self.pos_files if use_pos else self.files)
        d = np.load(p, allow_pickle=True)
        img = d["imgs"]
        gt = (d["gts"] > 0).astype(np.uint8)
        h, w = img.shape[-2:]
        if use_pos:
            z = int(self.rng.choice(self.pos_slices[p]))
            cy, cx = bbox_center(gt[z], self.rng, self.jitter)
        else:
            z = self.rng.randrange(img.shape[0])
            cy = self.rng.randrange(h)
            cx = self.rng.randrange(w)
        x = context_crop(norm_image(img), z, cy, cx, self.crop, self.context_slices)
        y = crop_with_pad(gt.astype(np.float32), z, cy, cx, self.crop)
        return torch.from_numpy(x).float(), torch.from_numpy(y)[None].float()


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.GroupNorm(4, cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(4, cout),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TinyUNet(nn.Module):
    def __init__(self, width: int, in_channels: int = 1):
        super().__init__()
        self.e1 = ConvBlock(in_channels, width)
        self.e2 = ConvBlock(width, width * 2)
        self.e3 = ConvBlock(width * 2, width * 4)
        self.b = ConvBlock(width * 4, width * 8)
        self.d3 = ConvBlock(width * 12, width * 4)
        self.d2 = ConvBlock(width * 6, width * 2)
        self.d1 = ConvBlock(width * 3, width)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.b(F.max_pool2d(e3, 2))
        d3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


def dice_loss(logits, target, eps=1e-6):
    prob = logits.sigmoid()
    inter = (prob * target).sum(dim=(1, 2, 3))
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (den + eps)).mean()


def focal_bce_loss(logits, target, alpha: float, gamma: float):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = logits.sigmoid()
    pt = prob * target + (1.0 - prob) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()


def collect_train_files(dataset: str, max_files: int, seed: int):
    files = []
    for d in DATASETS[dataset]["train_dirs"]:
        files.extend(sorted((WORKSPACE / d).glob("*.npz")))
    random.Random(seed).shuffle(files)
    return files[:max_files] if max_files > 0 else files


def train(args):
    files = collect_train_files(args.dataset, args.max_train_files, args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    ds = PatchDataset(
        files,
        args.crop_size,
        args.steps * args.batch_size,
        args.pos_ratio,
        args.jitter,
        args.context_slices,
        args.seed,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyUNet(args.width, args.context_slices).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = torch.tensor(args.pos_weight, device=device)
    metrics = out / "train_metrics.jsonl"
    started = time.time()
    losses = []
    for step, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
            if args.loss_mode == "focal_bce_dice":
                seg_loss = focal_bce_loss(logits, y, args.focal_alpha, args.focal_gamma)
            else:
                seg_loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            loss = seg_loss + args.dice_coeff * dice_loss(logits, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step == 1 or step % args.log_every == 0:
            row = {"step": step, "loss": losses[-1], "avg_loss": float(np.mean(losses[-args.log_every:])), "elapsed_sec": round(time.time() - started, 3)}
            print(json.dumps(row), flush=True)
            with metrics.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        if step >= args.steps:
            break
    torch.save({"model": model.state_dict(), "args": vars(args)}, out / "best.pt")
    peak_gpu_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        json.dumps(
            {
                "saved": str(out / "best.pt"),
                "train_files": len(files),
                "peak_gpu_gib": peak_gpu_gib,
            }
        ),
        flush=True,
    )


def sliding_predict(
    model,
    img: np.ndarray,
    crop: int,
    stride: int,
    batch_size: int,
    context_slices: int,
    device,
):
    vol = norm_image(img)
    d, h, w = vol.shape
    prob = np.zeros((d, h, w), dtype=np.float32)
    coords = [(y, x) for y in range(0, max(1, h - crop + 1), stride) for x in range(0, max(1, w - crop + 1), stride)]
    if not coords or coords[-1][0] != h - crop:
        coords.extend([(max(0, h - crop), x) for _, x in coords[: max(1, int(np.sqrt(len(coords) or 1))) ]])
    coords = sorted(set(coords + [(y, max(0, w - crop)) for y, _ in coords]))
    with torch.inference_mode():
        for z in range(d):
            patches = []
            locs = []
            for y, x in coords:
                patch = context_crop(vol, z, y + crop // 2, x + crop // 2, crop, context_slices)
                patches.append(torch.from_numpy(patch).float())
                locs.append((y, x))
                if len(patches) == batch_size:
                    run_patch_batch(model, patches, locs, prob[z], crop, device)
                    patches, locs = [], []
            if patches:
                run_patch_batch(model, patches, locs, prob[z], crop, device)
    return prob


def run_patch_batch(model, patches, locs, out2d, crop, device):
    x = torch.stack(patches, dim=0).to(device)
    p = model(x).sigmoid()[:, 0].float().cpu().numpy()
    h, w = out2d.shape
    for pred, (y, x0) in zip(p, locs):
        yy = min(crop, h - y)
        xx = min(crop, w - x0)
        out2d[y : y + yy, x0 : x0 + xx] = np.maximum(out2d[y : y + yy, x0 : x0 + xx], pred[:yy, :xx])


def postprocess(prob, threshold, min_voxels):
    mask = prob >= threshold
    labels, n = ndimage.label(mask)
    out = np.zeros(mask.shape, dtype=np.uint8)
    for idx in range(1, n + 1):
        comp = labels == idx
        if int(comp.sum()) >= min_voxels:
            out[comp] = 1
    return out


def eval_model(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    train_args = ckpt["args"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context_slices = int(train_args.get("context_slices", 1))
    model = TinyUNet(int(train_args["width"]), context_slices).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    val_files = []
    for p in sorted((WORKSPACE / "dataset/3D_val_npz").glob("*.npz")):
        if any(p.name.startswith(prefix) for prefix in DATASETS[args.dataset]["val_prefixes"]):
            val_files.append(p)
    if args.max_cases > 0:
        val_files = val_files[: args.max_cases]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    for i, p in enumerate(val_files, start=1):
        img = np.load(p, allow_pickle=True)["imgs"]
        gt = np.load(WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text" / p.name, allow_pickle=True)["gts"]
        prob = sliding_predict(
            model,
            img,
            int(train_args["crop_size"]),
            args.stride,
            args.batch_size,
            context_slices,
            device,
        )
        pred = postprocess(prob, args.threshold, args.min_voxels)
        metric = evaluate_segmentation(gt_npz=gt, seg_npz=pred, instance_label=1, class_ids=[1])
        row = {"file": p.name, **metric, "pred_voxels": int(pred.sum()), "gt_voxels": int((gt > 0).sum()), "elapsed_sec": round(time.time() - started, 3)}
        rows.append(row)
        print(json.dumps({"done": i, **row}, ensure_ascii=False), flush=True)
    def mean(key):
        vals = [float(r[key]) for r in rows if key in r and r[key] == r[key]]
        return float(np.mean(vals)) if vals else float("nan")
    summary = {"dataset": args.dataset, "n": len(rows), "mean_dsc": mean("DSC"), "mean_f1": mean("F1"), "mean_dsc_tp": mean("DSC_TP"), "threshold": args.threshold, "stride": args.stride, "min_voxels": args.min_voxels, "checkpoint": args.checkpoint}
    with (out / "patch_eval_results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "patch_eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({"summary": summary, "out_dir": str(out)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", choices=sorted(DATASETS), default="ct_lung")
    common.add_argument("--batch-size", type=int, default=32)
    common.add_argument("--width", type=int, default=32)
    p_train = sub.add_parser("train", parents=[common])
    p_train.add_argument("--out-dir", required=True)
    p_train.add_argument("--crop-size", type=int, default=160)
    p_train.add_argument("--steps", type=int, default=3000)
    p_train.add_argument("--max-train-files", type=int, default=3000)
    p_train.add_argument("--pos-ratio", type=float, default=0.8)
    p_train.add_argument("--pos-weight", type=float, default=6.0)
    p_train.add_argument("--dice-coeff", type=float, default=1.0)
    p_train.add_argument("--context-slices", type=int, choices=[1, 3, 5], default=1)
    p_train.add_argument("--loss-mode", choices=["bce_dice", "focal_bce_dice"], default="bce_dice")
    p_train.add_argument("--focal-alpha", type=float, default=0.75)
    p_train.add_argument("--focal-gamma", type=float, default=2.0)
    p_train.add_argument("--jitter", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=2e-4)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--num-workers", type=int, default=2)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--log-every", type=int, default=100)
    p_eval = sub.add_parser("eval", parents=[common])
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--out-dir", required=True)
    p_eval.add_argument("--threshold", type=float, default=0.5)
    p_eval.add_argument("--stride", type=int, default=80)
    p_eval.add_argument("--min-voxels", type=int, default=16)
    p_eval.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()
    random.seed(getattr(args, "seed", 42))
    np.random.seed(getattr(args, "seed", 42))
    torch.manual_seed(getattr(args, "seed", 42))
    train(args) if args.cmd == "train" else eval_model(args)


if __name__ == "__main__":
    main()
