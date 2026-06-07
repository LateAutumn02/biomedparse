#!/usr/bin/env python3
"""Train/evaluate a lightweight 2D lesion proposal U-Net for low-F1 lesions."""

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
        "modality": "CT",
    },
    "ct_lnq": {
        "train_dirs": ["dataset/3D_train_npz_all/CT/CT_LymphNode"],
        "val_prefixes": ["CT_LNQ_"],
        "modality": "CT",
    },
    "mr_wmh": {
        "train_dirs": ["dataset/3D_train_npz_all/MRI/MR_WMH_FLAIR", "dataset/3D_train_npz_all/MRI/MR_WMH_T1"],
        "val_prefixes": ["MR_WMH_"],
        "modality": "MR",
    },
    "mr_isles": {
        "train_dirs": ["dataset/3D_train_npz_all/MRI/MR_ISLES_ADC", "dataset/3D_train_npz_all/MRI/MR_ISLES_DWI"],
        "val_prefixes": ["MR_ISLES2022_"],
        "modality": "MR",
    },
}


def norm_image(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    return np.clip(img, 0.0, 1.0)


def resize_2d(arr: torch.Tensor, size: int, mode: str) -> torch.Tensor:
    arr = arr[None, None].float()
    out = F.interpolate(
        arr,
        size=(size, size),
        mode="nearest" if mode == "mask" else "bilinear",
        align_corners=False if mode != "mask" else None,
    )
    return out[0, 0]


class SliceDataset(Dataset):
    def __init__(self, files: list[Path], image_size: int, length: int, pos_ratio: float, seed: int):
        self.files = files
        self.image_size = image_size
        self.length = length
        self.pos_ratio = pos_ratio
        self.rng = random.Random(seed)
        self.pos_index: dict[Path, np.ndarray] = {}
        for path in self.files:
            try:
                gt = np.load(path, allow_pickle=True)["gts"]
                pos = np.where(gt.reshape(gt.shape[0], -1).sum(axis=1) > 0)[0]
                if len(pos):
                    self.pos_index[path] = pos
            except Exception:
                pass
        self.pos_files = list(self.pos_index)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        use_pos = self.pos_files and self.rng.random() < self.pos_ratio
        path = self.rng.choice(self.pos_files if use_pos else self.files)
        data = np.load(path, allow_pickle=True)
        img = data["imgs"]
        gt = (data["gts"] > 0).astype(np.uint8)
        if use_pos and path in self.pos_index:
            z = int(self.rng.choice(self.pos_index[path]))
        else:
            z = self.rng.randrange(img.shape[0])

        x = torch.from_numpy(norm_image(img[z]))
        y = torch.from_numpy(gt[z].astype(np.float32))
        x = resize_2d(x, self.image_size, "image")
        y = resize_2d(y, self.image_size, "mask")
        return x[None], y[None]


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
    def __init__(self, width: int = 24):
        super().__init__()
        self.e1 = ConvBlock(1, width)
        self.e2 = ConvBlock(width, width * 2)
        self.e3 = ConvBlock(width * 2, width * 4)
        self.b = ConvBlock(width * 4, width * 8)
        self.d3 = ConvBlock(width * 8 + width * 4, width * 4)
        self.d2 = ConvBlock(width * 4 + width * 2, width * 2)
        self.d1 = ConvBlock(width * 2 + width, width)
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


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    prob = logits.sigmoid()
    inter = (prob * target).sum(dim=(1, 2, 3))
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def train(args):
    cfg = DATASETS[args.dataset]
    files: list[Path] = []
    for d in cfg["train_dirs"]:
        files.extend(sorted((WORKSPACE / d).glob("*.npz")))
    if args.max_train_files > 0:
        random.Random(args.seed).shuffle(files)
        files = files[: args.max_train_files]
    if not files:
        raise RuntimeError(f"No train files for {args.dataset}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    ds = SliceDataset(files, args.image_size, args.steps, args.pos_ratio, args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyUNet(args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = torch.tensor(args.pos_weight, device=device)
    metrics = out_dir / "train_metrics.jsonl"
    started = time.time()
    losses = []
    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            loss = bce + args.dice_coeff * dice_loss(logits, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step == 1 or step % args.log_every == 0:
            row = {
                "step": step,
                "loss": losses[-1],
                "avg_loss": float(np.mean(losses[-args.log_every :])),
                "elapsed_sec": round(time.time() - started, 3),
            }
            print(json.dumps(row), flush=True)
            with metrics.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        if step >= args.steps:
            break
    torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "best.pt")
    print(json.dumps({"saved": str(out_dir / "best.pt"), "files": len(files)}), flush=True)


def postprocess_mask(prob: np.ndarray, threshold: float, min_voxels: int):
    mask = prob >= threshold
    if min_voxels <= 0:
        return mask.astype(np.uint8)
    labels, n = ndimage.label(mask)
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, n + 1):
        comp = labels == i
        if int(comp.sum()) >= min_voxels:
            out[comp] = 1
    return out


def predict_volume(model: nn.Module, img: np.ndarray, image_size: int, device: torch.device, batch_size: int):
    model.eval()
    probs = []
    with torch.inference_mode():
        for start in range(0, img.shape[0], batch_size):
            batch = []
            orig_hw = img.shape[1:]
            for z in range(start, min(start + batch_size, img.shape[0])):
                x = torch.from_numpy(norm_image(img[z]))
                batch.append(resize_2d(x, image_size, "image"))
            x = torch.stack(batch, dim=0)[:, None].to(device)
            logits = model(x)
            prob = logits.sigmoid()
            prob = F.interpolate(prob, size=orig_hw, mode="bilinear", align_corners=False)
            probs.append(prob[:, 0].float().cpu().numpy())
    return np.concatenate(probs, axis=0)


def eval_model(args):
    cfg = DATASETS[args.dataset]
    val_files = []
    val_root = WORKSPACE / "dataset/3D_val_npz"
    for p in sorted(val_root.glob("*.npz")):
        if any(p.name.startswith(prefix) for prefix in cfg["val_prefixes"]):
            val_files.append(p)
    if args.max_cases > 0:
        val_files = val_files[: args.max_cases]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    train_args = ckpt.get("args", {})
    model = TinyUNet(int(train_args.get("width", args.width))).to(device)
    model.load_state_dict(ckpt["model"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    for idx, path in enumerate(val_files, start=1):
        gt_path = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text" / path.name
        data = np.load(path, allow_pickle=True)
        gt = np.load(gt_path, allow_pickle=True)["gts"]
        prob = predict_volume(model, data["imgs"], args.image_size, device, args.batch_size)
        pred = postprocess_mask(prob, args.threshold, args.min_voxels)
        metric = evaluate_segmentation(gt_npz=gt, seg_npz=pred, instance_label=1, class_ids=[1])
        row = {
            "file": path.name,
            **metric,
            "pred_voxels": int(pred.sum()),
            "gt_voxels": int((gt > 0).sum()),
            "elapsed_sec": round(time.time() - started, 3),
        }
        rows.append(row)
        print(json.dumps({"done": idx, **row}, ensure_ascii=False), flush=True)

    def mean(key):
        vals = [float(r[key]) for r in rows if key in r and r[key] == r[key]]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "dataset": args.dataset,
        "n": len(rows),
        "mean_dsc": mean("DSC"),
        "mean_f1": mean("F1"),
        "mean_dsc_tp": mean("DSC_TP"),
        "checkpoint": args.checkpoint,
        "threshold": args.threshold,
        "min_voxels": args.min_voxels,
    }
    with (out_dir / "proposal_eval_results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "proposal_eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({"summary": summary, "out_dir": str(out_dir)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", choices=sorted(DATASETS), default="ct_lung")
    common.add_argument("--image-size", type=int, default=256)
    common.add_argument("--batch-size", type=int, default=8)
    common.add_argument("--width", type=int, default=24)

    p_train = sub.add_parser("train", parents=[common])
    p_train.add_argument("--out-dir", required=True)
    p_train.add_argument("--steps", type=int, default=1200)
    p_train.add_argument("--pos-ratio", type=float, default=0.75)
    p_train.add_argument("--pos-weight", type=float, default=8.0)
    p_train.add_argument("--dice-coeff", type=float, default=1.0)
    p_train.add_argument("--lr", type=float, default=2e-4)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--max-train-files", type=int, default=2500)
    p_train.add_argument("--num-workers", type=int, default=0)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--log-every", type=int, default=50)
    p_train.add_argument("--amp", action="store_true", default=True)

    p_eval = sub.add_parser("eval", parents=[common])
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--out-dir", required=True)
    p_eval.add_argument("--threshold", type=float, default=0.35)
    p_eval.add_argument("--min-voxels", type=int, default=8)
    p_eval.add_argument("--max-cases", type=int, default=0)

    args = parser.parse_args()
    random.seed(getattr(args, "seed", 42))
    np.random.seed(getattr(args, "seed", 42))
    torch.manual_seed(getattr(args, "seed", 42))
    if args.cmd == "train":
        train(args)
    else:
        eval_model(args)


if __name__ == "__main__":
    main()
