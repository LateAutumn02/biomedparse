"""Hard-focused tumor fine-tuning for BiomedParse.

This is the first problem-2 training entrypoint:

- sample mostly from low-F1 matched training data;
- mix in preserve samples to reduce DSC_TP/Dice regression;
- freeze backbone and language encoder;
- train decoder adapters/classifier/mask embedding only by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from torch.utils.data import DataLoader, Dataset


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
sys.path.insert(0, str(BIO_ROOT))

from src.losses.biomedparse_loss import BiomedParseLoss3DCLSConsistency, ExistenceMarginLoss  # noqa: E402


DEFAULT_HARD = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_hard_train_manifest.tsv"
DEFAULT_PRESERVE = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_preserve_train_manifest.tsv"
DEFAULT_CKPT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_OUT = WORKSPACE / "BiomedParse_runtime/train_outputs/tumor_hard_finetune"


def read_manifest(path: Path):
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
    for row in rows:
        row["path"] = WORKSPACE / row["file"]
    return rows


def pad_resize_volume(vol: np.ndarray, size: int, mode: str) -> torch.Tensor:
    d, h, w = vol.shape
    if h > w:
        left = (h - w) // 2
        right = h - w - left
        vol = np.pad(vol, ((0, 0), (0, 0), (left, right)), constant_values=0)
    elif w > h:
        left = (w - h) // 2
        right = w - h - left
        vol = np.pad(vol, ((0, 0), (left, right), (0, 0)), constant_values=0)

    tensor = torch.from_numpy(vol).unsqueeze(0).float()
    interp_mode = "nearest" if mode == "mask" else "bicubic"
    resized = F.interpolate(
        tensor,
        size=(size, size),
        mode=interp_mode,
        align_corners=None if interp_mode == "nearest" else False,
    ).squeeze(0)
    return resized


def sample_window(img: torch.Tensor, mask: torch.Tensor, max_slices: int):
    if img.shape[0] <= max_slices:
        return img, mask

    positive = mask.reshape(mask.shape[0], -1).sum(dim=1) > 0
    pos = torch.nonzero(positive, as_tuple=False).flatten()
    if len(pos) == 0:
        center = img.shape[0] // 2
        start = max(0, min(center - max_slices // 2, img.shape[0] - max_slices))
        return img[start : start + max_slices], mask[start : start + max_slices]

    # Bias windows toward lesion edges; F1 failures are often miss/partial-hit cases.
    edge = int(random.choice([int(pos[0]), int(pos[-1])]))
    start = random.randint(max(0, edge - max_slices + 1), min(edge, img.shape[0] - max_slices))
    return img[start : start + max_slices], mask[start : start + max_slices]


class ManifestDataset(Dataset):
    def __init__(self, rows, image_size: int, max_slices: int, seed: int):
        self.rows = list(rows)
        self.image_size = image_size
        self.max_slices = max_slices
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx % len(self.rows)]
        data = np.load(row["path"], allow_pickle=True)
        img = data["imgs"].astype(np.float32)
        mask = (data["gts"] > 0).astype(np.float32)

        img_t = pad_resize_volume(img, self.image_size, "image").clamp(0, 255)
        mask_t = pad_resize_volume(mask, self.image_size, "mask")
        img_t, mask_t = sample_window(img_t, mask_t, self.max_slices)

        return {
            "image": img_t.to(torch.uint8),
            "mask": (mask_t > 0).to(torch.uint8),
            "text": row["prompt"],
            "dataset": row["dataset"],
            "file": row["file"],
        }


class MixedHardPreserveDataset(Dataset):
    def __init__(self, hard_rows, preserve_rows, image_size, max_slices, hard_ratio, length, seed):
        self.hard = ManifestDataset(hard_rows, image_size, max_slices, seed)
        self.preserve = ManifestDataset(preserve_rows, image_size, max_slices, seed + 1)
        self.hard_ratio = hard_ratio
        self.length = length
        self.rng = random.Random(seed)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.rng.random() < self.hard_ratio or len(self.preserve) == 0:
            return self.hard[self.rng.randrange(len(self.hard))]
        return self.preserve[self.rng.randrange(len(self.preserve))]


class WeightedBCEWithLogitsLoss(torch.nn.Module):
    def __init__(self, pos_weight: float):
        super().__init__()
        self.pos_weight = float(pos_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pos_weight = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)


class BCEFocalTverskyLoss(torch.nn.Module):
    """BCE plus a recall-biased Focal-Tversky term, returned as voxelwise loss.

    BiomedParseLoss3DCLSConsistency expects the segmentation loss to have the
    same shape as logits. The Tversky term is computed per 3D prompt mask and
    broadcast back over voxels so the existing loss aggregation remains intact.
    """

    def __init__(self, coeff: float, alpha: float, beta: float, gamma: float, eps: float = 1e-6):
        super().__init__()
        self.coeff = float(coeff)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        probs = logits.sigmoid()
        dims = (2, 3, 4)
        tp = (probs * target).sum(dim=dims)
        fp = (probs * (1.0 - target)).sum(dim=dims)
        fn = ((1.0 - probs) * target).sum(dim=dims)
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        focal_tversky = (1.0 - tversky).clamp_min(0.0).pow(self.gamma)
        return bce + self.coeff * focal_tversky.view(logits.shape[0], logits.shape[1], 1, 1, 1)


def collate_fn(batch):
    item = batch[0]
    return (
        item["image"].unsqueeze(0),
        item["mask"].unsqueeze(0).unsqueeze(1),
        [item["text"]],
        [item["dataset"]],
        [item["file"]],
    )


def build_model(checkpoint: Path, adapter_rank: int, adapter_scale: float, train_mode: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(BIO_ROOT / "configs/model"), job_name="tumor_hard_finetune", version_base=None):
        cfg = compose(config_name="biomedparse_3D")
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))

    predictor = model.sem_seg_head.predictor
    if hasattr(predictor, "enable_adapters"):
        predictor.enable_adapters(rank=adapter_rank, scale=adapter_scale, include_classifier=True)

    for p in model.parameters():
        p.requires_grad = False

    train_keywords = {
        "adapters": ["decoder_adapters", "classifier_adapters", "classifier"],
        "adapters_mask": ["decoder_adapters", "classifier_adapters", "classifier", "mask_embed"],
        "decoder": ["transformer_", "classifier_", "classifier", "mask_embed", "input_proj"],
    }[train_mode]

    for name, p in predictor.named_parameters():
        if any(key in name for key in train_keywords):
            p.requires_grad = True

    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-manifest", default=str(DEFAULT_HARD))
    parser.add_argument("--preserve-manifest", default=str(DEFAULT_PRESERVE))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--val-steps", type=int, default=80)
    parser.add_argument("--hard-ratio", type=float, default=0.7)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--max-slices", type=int, default=2)
    parser.add_argument("--slice-batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--adapter-rank", type=int, default=16)
    parser.add_argument("--adapter-scale", type=float, default=0.1)
    parser.add_argument("--train-mode", choices=["adapters", "adapters_mask", "decoder"], default="adapters_mask")
    parser.add_argument("--seg-loss-mode", choices=["bce", "pos_bce", "bce_focal_tversky"], default="bce")
    parser.add_argument("--seg-pos-weight", type=float, default=1.0)
    parser.add_argument("--tversky-coeff", type=float, default=0.4)
    parser.add_argument("--tversky-alpha", type=float, default=0.3)
    parser.add_argument("--tversky-beta", type=float, default=0.7)
    parser.add_argument("--tversky-gamma", type=float, default=0.75)
    parser.add_argument("--existence-margin-coeff", type=float, default=0.0)
    parser.add_argument("--existence-margin", type=float, default=1.0)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    hard_rows = read_manifest(Path(args.hard_manifest))
    preserve_rows = read_manifest(Path(args.preserve_manifest))
    train_ds = MixedHardPreserveDataset(
        hard_rows,
        preserve_rows,
        image_size=args.image_size,
        max_slices=args.max_slices,
        hard_ratio=args.hard_ratio,
        length=args.steps_per_epoch,
        seed=args.seed,
    )
    val_ds = MixedHardPreserveDataset(
        hard_rows,
        preserve_rows,
        image_size=args.image_size,
        max_slices=args.max_slices,
        hard_ratio=args.hard_ratio,
        length=args.val_steps,
        seed=args.seed + 1000,
    )
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), "hard": len(hard_rows), "preserve": len(preserve_rows)}, ensure_ascii=False), flush=True)

    model = build_model(Path(args.checkpoint), args.adapter_rank, args.adapter_scale, args.train_mode).to(device)
    total, trainable = count_params(model)
    print(json.dumps({"params_total": total, "params_trainable": trainable, "trainable_pct": trainable / total * 100}, ensure_ascii=False), flush=True)

    if args.seg_loss_mode == "bce":
        seg_loss = torch.nn.BCEWithLogitsLoss(reduction="none")
    elif args.seg_loss_mode == "pos_bce":
        seg_loss = WeightedBCEWithLogitsLoss(pos_weight=args.seg_pos_weight)
    else:
        seg_loss = BCEFocalTverskyLoss(
            coeff=args.tversky_coeff,
            alpha=args.tversky_alpha,
            beta=args.tversky_beta,
            gamma=args.tversky_gamma,
        )

    existence_margin_loss = None
    if args.existence_margin_coeff > 0:
        existence_margin_loss = ExistenceMarginLoss(margin=args.existence_margin)

    loss_fn = BiomedParseLoss3DCLSConsistency(
        loss=seg_loss,
        cls_coeff=1.0,
        consistency_coeff=0.2,
        existence_margin_loss=existence_margin_loss,
        existence_margin_coeff=args.existence_margin_coeff,
    )
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]

    metrics_path = out_dir / "train_metrics.jsonl"
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        started = time.time()
        for step, (image, mask, text, dataset, file_id) in enumerate(train_loader, start=1):
            image = image.to(device)
            mask = mask.to(device)
            optim.zero_grad(set_to_none=True)
            if autocast_dtype is None:
                out = model({"image": image, "text": text}, mode="train", slice_batch_size=args.slice_batch_size)
                loss = loss_fn(out["predictions"], mask)
            else:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    out = model({"image": image, "text": text}, mode="train", slice_batch_size=args.slice_batch_size)
                    loss = loss_fn(out["predictions"], mask)
            loss.backward()
            optim.step()

            losses.append(float(loss.detach().cpu()))
            if step == 1 or step % args.log_every == 0:
                row = {
                    "phase": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": losses[-1],
                    "avg_loss": float(np.mean(losses[-args.log_every :])),
                    "dataset": dataset[0],
                    "file": file_id[0],
                    "elapsed_sec": round(time.time() - started, 3),
                }
                print(json.dumps(row, ensure_ascii=False), flush=True)
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        model.eval()
        val_losses = []
        with torch.inference_mode():
            for image, mask, text, dataset, file_id in val_loader:
                image = image.to(device)
                mask = mask.to(device)
                if autocast_dtype is None:
                    out = model({"image": image, "text": text}, mode="train", slice_batch_size=args.slice_batch_size)
                    val_loss = loss_fn(out["predictions"], mask)
                else:
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                        out = model({"image": image, "text": text}, mode="train", slice_batch_size=args.slice_batch_size)
                        val_loss = loss_fn(out["predictions"], mask)
                val_losses.append(float(val_loss.detach().cpu()))

        mean_train = float(np.mean(losses))
        mean_val = float(np.mean(val_losses))
        summary = {
            "phase": "epoch",
            "epoch": epoch,
            "train_loss": mean_train,
            "val_loss": mean_val,
            "elapsed_sec": round(time.time() - started, 3),
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "epoch": epoch,
            "val_loss": mean_val,
            "args": vars(args),
        }
        torch.save(ckpt, out_dir / f"epoch_{epoch:02d}.pt")
        if mean_val < best_val:
            best_val = mean_val
            torch.save(ckpt, out_dir / "best.pt")


if __name__ == "__main__":
    main()
