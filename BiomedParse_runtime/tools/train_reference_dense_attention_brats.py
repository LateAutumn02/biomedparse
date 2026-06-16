"""Validate masked reference-image cross-attention on BraTS-T1c class 1.

This experiment freezes the complete pretrained BiomedParse model and trains
only a zero-initialized dense query-reference attention branch at res5.
"""

from __future__ import annotations

import argparse
import json
import math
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reference_vector_index import SliceVectorIndex  # noqa: E402
from src.model.reference_dense_attention import ReferenceDenseAttention  # noqa: E402


TRAIN_DIR = WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1c"
VAL_IMAGE_DIR = WORKSPACE / "dataset/3D_val_npz"
VAL_GT_DIR = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"
INDEX_DIR = WORKSPACE / "BiomedParse_runtime/reference_indices/MRI__MR_BraTS-T1c"
CHECKPOINT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
OUTPUT_DIR = (
    WORKSPACE
    / "BiomedParse_runtime/train_outputs/reference_dense_attention_brats_t1c"
)
TRAIN_PROMPT = (
    "non-enhancing tumor core in head post-contrast T1-weighted MR"
)

PROFILES = {
    "brats_t1c_core": {
        "train_dir": TRAIN_DIR,
        "index_dir": INDEX_DIR,
        "val_pattern": "MR_BraTS-T1c*.npz",
        "class_id": 1,
        "wrong_class_id": 2,
        "train_prompt": TRAIN_PROMPT,
        "output_dir": OUTPUT_DIR,
        "survey_dice": 0.574498,
    },
    "brats_t2f_enhancing": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T2f",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices/MRI__MR_BraTS-T2f",
        "val_pattern": "MR_BraTS-T2f*.npz",
        "class_id": 3,
        "wrong_class_id": 2,
        "train_prompt": "enhancing tissue in head MR T2 FLAIR",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_brats_t2f_enhancing",
        "survey_dice": 0.520694,
    },
    "brats_t1n_cavity": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1n",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices/MRI__MR_BraTS-T1n",
        "val_pattern": "MR_BraTS-T1n*.npz",
        "class_id": 4,
        "wrong_class_id": 2,
        "train_prompt": "resection cavity in head MR naive T1",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_brats_t1n_cavity",
        "survey_dice": 0.795223,
    },
    "crossmoda_extra_meatal": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_T1c_crossMoDA_Tumor_Cochlea",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices/MRI__MR_T1c_crossMoDA_Tumor_Cochlea",
        "val_pattern": "MR_crossmoda*.npz",
        "class_id": 2,
        "wrong_class_id": 4,
        "train_prompt": "extra-meatal region of vestibular schwannoma in brain MR",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_crossmoda_extra_meatal",
        "survey_dice": 0.739119,
    },
}


def square_resize(array: np.ndarray, size: int, is_mask: bool) -> torch.Tensor:
    """Match the survey's square padding while using nearest for masks."""
    tensor = torch.from_numpy(array).float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    height, width = tensor.shape[-2:]
    if height > width:
        left = (height - width) // 2
        right = height - width - left
        padding = (left, right, 0, 0)
    else:
        top = (width - height) // 2
        bottom = width - height - top
        padding = (0, 0, top, bottom)
    tensor = F.pad(tensor.unsqueeze(1), padding)
    mode = "nearest" if is_mask else "bicubic"
    tensor = F.interpolate(
        tensor,
        size=(size, size),
        mode=mode,
        align_corners=None if is_mask else False,
    )
    return tensor.squeeze(1)


def pack_25d(image: np.ndarray, center: int) -> np.ndarray:
    previous = max(center - 1, 0)
    following = min(center + 1, image.shape[0] - 1)
    return np.stack(
        (image[previous], image[center], image[following]), axis=0
    )


def positive_slices(labels: np.ndarray, class_id: int) -> np.ndarray:
    return np.flatnonzero(
        (labels == class_id).reshape(labels.shape[0], -1).any(axis=1)
    )


def load_reference(
    result: dict,
    class_id: int,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(result["file"]) as data:
        image = data["imgs"]
        labels = data["gts"]
    center = int(result["slice_id"])
    reference_image = square_resize(
        pack_25d(image, center).astype(np.float32), image_size, False
    ).clamp(0, 255)
    reference_mask = square_resize(
        (labels[center] == class_id).astype(np.float32), image_size, True
    )
    return reference_image.to(torch.uint8), (reference_mask > 0).to(torch.uint8)


class BraTSReferenceDataset(Dataset):
    def __init__(
        self,
        root: Path,
        index: SliceVectorIndex,
        image_size: int,
        length: int,
        top_k: int,
        seed: int,
        class_id: int,
    ):
        self.files = sorted(root.glob("*.npz"))
        self.index = index
        self.image_size = image_size
        self.length = length
        self.top_k = top_k
        self.seed = seed
        self.class_id = int(class_id)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.length

    def __getitem__(self, item: int):
        rng = random.Random(
            self.seed + item + self.epoch * max(self.length, 1)
        )
        for _ in range(20):
            query_path = rng.choice(self.files)
            with np.load(query_path) as data:
                query_image = data["imgs"]
                query_labels = data["gts"]
            positives = positive_slices(query_labels, self.class_id)
            if len(positives):
                break
        else:
            raise RuntimeError("Could not sample a positive BraTS class-1 slice")

        center = int(rng.choice(positives.tolist()))
        query_vector = self.index.vector_for(query_path, center)
        candidates = self.index.search(
            query_vector,
            class_id=self.class_id,
            exclude_file=query_path,
            top_k=self.top_k,
        )
        if not candidates:
            return self[(item + 1) % self.length]
        selected = rng.choice(candidates)
        reference_image, reference_mask = load_reference(
            selected, self.class_id, self.image_size
        )
        query_image = square_resize(
            pack_25d(query_image, center).astype(np.float32),
            self.image_size,
            False,
        ).clamp(0, 255)
        target = square_resize(
            (query_labels[center] == self.class_id).astype(np.float32),
            self.image_size,
            True,
        )
        return {
            "image": query_image.to(torch.uint8),
            "target": (target > 0).to(torch.float32),
            "reference_image": reference_image,
            "reference_mask": reference_mask.to(torch.float32),
            "query_file": query_path.name,
            "query_slice": center,
            "reference_file": Path(selected["file"]).name,
            "reference_slice": int(selected["slice_id"]),
            "reference_score": float(selected["score"]),
        }


def collate_one(batch):
    item = batch[0]
    return {
        key: value.unsqueeze(0) if torch.is_tensor(value) else value
        for key, value in item.items()
    }


def build_model(
    checkpoint: Path,
    hidden_dim: int,
    heads: int,
    grid: int,
    use_gate: bool = False,
    train_decoder_adapters: bool = False,
    adapter_rank: int = 8,
    train_full_segmentation_head: bool = False,
    reference_output_init_std: float = 0.0,
    reference_feature_ratio: float = 0.0,
):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(BIO_ROOT / "configs/model"),
        job_name="reference_dense_attention_brats",
        version_base=None,
    ):
        cfg = compose(config_name="biomedparse_3D")
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    model.reference_prompt_encoder = None
    model.reference_dense_fusion = ReferenceDenseAttention(
        in_channels=1536,
        hidden_dim=hidden_dim,
        num_heads=heads,
        grid_size=grid,
        use_gate=use_gate,
        output_init_std=reference_output_init_std,
        feature_ratio=reference_feature_ratio,
    )
    if train_decoder_adapters:
        model.sem_seg_head.predictor.enable_adapters(
            rank=adapter_rank, scale=0.1, include_classifier=False
        )
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.reference_dense_fusion.parameters():
        parameter.requires_grad = True
    if train_full_segmentation_head:
        for parameter in model.sem_seg_head.parameters():
            parameter.requires_grad = True
        # The language encoder is shared with prompt encoding and remains
        # frozen even when the complete segmentation head is trainable.
        for parameter in model.sem_seg_head.predictor.language_encoder.parameters():
            parameter.requires_grad = False
        for module_name in (
            "output_deconv",
            "layer_norm",
            "output_conv",
            "output_conv2",
        ):
            module = getattr(model, module_name, None)
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad = True
    if train_decoder_adapters:
        for name, parameter in model.sem_seg_head.predictor.named_parameters():
            if "decoder_adapters" in name:
                parameter.requires_grad = True
    for module in model.modules():
        if hasattr(module, "boltzmann_sampling") and isinstance(
            module.boltzmann_sampling, dict
        ):
            module.boltzmann_sampling = dict(module.boltzmann_sampling)
            module.boltzmann_sampling["do_boltzmann"] = False
    return model


def forward_slice(
    model,
    image: torch.Tensor,
    prompt: str | list[str],
    reference_image: torch.Tensor | None = None,
    reference_mask: torch.Tensor | None = None,
    prompt_features: dict | None = None,
    return_existence: bool = False,
):
    inputs = {
        "image": image,
        "text": [prompt] if isinstance(prompt, str) else prompt,
        "prepacked_25d": True,
        "prompt_eval": True,
    }
    if prompt_features is not None:
        inputs["prompt_features"] = prompt_features
    if reference_image is not None:
        inputs["reference_image"] = reference_image
        inputs["reference_mask"] = reference_mask
    output = model(inputs, mode="train", slice_batch_size=1)
    logits = output["predictions"]["pred_gmasks"][:, 0, 0].unsqueeze(1)
    if return_existence:
        existence = output["predictions"]["object_existence"][:, 0, 0]
        return logits, existence
    return logits


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor):
    if logits.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, logits.shape[-2:], mode="nearest")
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    intersection = (probability * target).flatten(1).sum(dim=1)
    denominator = probability.flatten(1).sum(dim=1) + target.flatten(1).sum(
        dim=1
    )
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    return bce + dice_loss.mean()


def dice_from_logits(logits: torch.Tensor, target: torch.Tensor, threshold: float):
    if logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(
            logits, target.shape[-2:], mode="bilinear", align_corners=False
        )
    prediction = logits.sigmoid() > threshold
    target = target.bool()
    intersection = (prediction & target).flatten(1).sum(dim=1).float()
    denominator = prediction.flatten(1).sum(dim=1) + target.flatten(1).sum(
        dim=1
    )
    return (2.0 * intersection + 1e-6) / (denominator + 1e-6)


def retrieval_vector(model, image: np.ndarray, center: int, device):
    packed = square_resize(
        pack_25d(image, center).astype(np.float32), 224, False
    ).clamp(0, 255)
    normalized = (
        packed.unsqueeze(0).to(device) - model.pixel_mean.mean()
    ) / model.pixel_std.mean()
    with torch.inference_mode():
        feature = model.backbone(normalized)["res5"].mean(dim=(2, 3))
        feature = F.normalize(feature.float(), dim=1)
    return feature[0].cpu().numpy()


def validation_samples(
    model,
    index: SliceVectorIndex,
    device,
    image_size: int,
    max_cases: int,
    val_pattern: str,
    class_id: int,
    wrong_class_id: int,
):
    files = sorted(VAL_IMAGE_DIR.glob(val_pattern))
    samples = []
    for image_path in files:
        gt_path = VAL_GT_DIR / image_path.name
        if not gt_path.exists():
            continue
        with np.load(image_path, allow_pickle=True) as data:
            image = data["imgs"]
            prompts = data["text_prompts"].item()
        with np.load(gt_path) as data:
            labels = data["gts"]
        positives = positive_slices(labels, class_id)
        if not len(positives):
            continue
        areas = np.asarray(
            [(labels[z] == class_id).sum() for z in positives]
        )
        center = int(positives[int(areas.argmax())])
        vector = retrieval_vector(model, image, center, device)
        correct = index.search(vector, class_id=class_id, top_k=1)
        wrong = index.search(vector, class_id=wrong_class_id, top_k=1)
        if not correct or not wrong:
            continue
        query = square_resize(
            pack_25d(image, center).astype(np.float32), image_size, False
        ).clamp(0, 255)
        target = square_resize(
            (labels[center] == class_id).astype(np.float32), image_size, True
        )
        correct_image, correct_mask = load_reference(
            correct[0], class_id, image_size
        )
        wrong_image, wrong_mask = load_reference(
            wrong[0], wrong_class_id, image_size
        )
        samples.append(
            {
                "file": image_path.name,
                "slice": center,
                "prompt": prompts[str(class_id)],
                "image": query.to(torch.uint8),
                "target": (target > 0).to(torch.float32),
                "correct_image": correct_image,
                "correct_mask": correct_mask.to(torch.float32),
                "correct_file": Path(correct[0]["file"]).name,
                "correct_slice": int(correct[0]["slice_id"]),
                "correct_score": float(correct[0]["score"]),
                "wrong_image": wrong_image,
                "wrong_mask": wrong_mask.to(torch.float32),
                "wrong_file": Path(wrong[0]["file"]).name,
                "wrong_slice": int(wrong[0]["slice_id"]),
                "wrong_score": float(wrong[0]["score"]),
            }
        )
        if max_cases > 0 and len(samples) >= max_cases:
            break
    return samples


def evaluate(model, samples, device, threshold: float):
    rows = []
    model.eval()
    with torch.inference_mode():
        for sample in samples:
            image = sample["image"].unsqueeze(0).to(device)
            target = sample["target"].unsqueeze(0).to(device)
            conditions = {
                "text_only": (None, None),
                "correct_reference": (
                    sample["correct_image"].unsqueeze(0).to(device),
                    sample["correct_mask"].unsqueeze(0).to(device),
                ),
                "wrong_reference": (
                    sample["wrong_image"].unsqueeze(0).to(device),
                    sample["wrong_mask"].unsqueeze(0).to(device),
                ),
            }
            for condition, (reference_image, reference_mask) in conditions.items():
                logits = forward_slice(
                    model,
                    image,
                    sample["prompt"],
                    reference_image,
                    reference_mask,
                )
                dice = float(
                    dice_from_logits(logits, target, threshold)[0].cpu()
                )
                rows.append(
                    {
                        "file": sample["file"],
                        "slice": sample["slice"],
                        "condition": condition,
                        "dice": dice,
                        "reference_file": (
                            sample["correct_file"]
                            if condition == "correct_reference"
                            else sample["wrong_file"]
                            if condition == "wrong_reference"
                            else ""
                        ),
                    }
                )
    return rows


def summarize(rows):
    conditions = sorted({row["condition"] for row in rows})
    means = {
        condition: float(
            np.mean(
                [row["dice"] for row in rows if row["condition"] == condition]
            )
        )
        for condition in conditions
    }
    return {
        "by_condition": means,
        "reference_gain": means["correct_reference"] - means["text_only"],
        "correct_wrong_gap": (
            means["correct_reference"] - means["wrong_reference"]
        ),
    }


def trainable_state_dict(model):
    names = {
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in names
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="brats_t1c_core")
    parser.add_argument("--train-dir", default="")
    parser.add_argument("--index-dir", default="")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--reference-grid", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-val-cases", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-smoke-test", action="store_true")
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    train_dir = Path(args.train_dir) if args.train_dir else Path(profile["train_dir"])
    index_dir = Path(args.index_dir) if args.index_dir else Path(profile["index_dir"])
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(profile["output_dir"])
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {**vars(args), "resolved_profile": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in profile.items()
            }},
            file,
            indent=2,
        )

    index = SliceVectorIndex(index_dir)
    dataset = BraTSReferenceDataset(
        train_dir,
        index,
        args.image_size,
        args.steps_per_epoch,
        args.retrieval_top_k,
        args.seed,
        profile["class_id"],
    )
    if args.data_smoke_test:
        sample = dataset[0]
        print(
            json.dumps(
                {
                    key: list(value.shape) if torch.is_tensor(value) else value
                    for key, value in sample.items()
                }
            )
        )
        return

    device = torch.device(args.device)
    model = build_model(
        Path(args.checkpoint),
        args.hidden_dim,
        args.attention_heads,
        args.reference_grid,
    ).to(device)
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(json.dumps({"device": str(device), "trainable_params": trainable}))

    samples = validation_samples(
        model,
        index,
        device,
        args.image_size,
        args.max_val_cases,
        profile["val_pattern"],
        profile["class_id"],
        profile["wrong_class_id"],
    )
    print(json.dumps({"validation_samples": len(samples)}), flush=True)
    baseline_rows = evaluate(model, samples, device, args.threshold)
    baseline_summary = summarize(baseline_rows)
    print(
        json.dumps({"phase": "baseline", **baseline_summary}),
        flush=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_one,
    )
    optimizer = torch.optim.AdamW(
        model.reference_dense_fusion.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = max(args.epochs * args.steps_per_epoch, 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: 0.05
        + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)),
    )
    amp_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "none": None,
    }[args.amp]
    metrics_path = output_dir / "metrics.jsonl"
    best_gain = -float("inf")

    for epoch in range(1, args.epochs + 1):
        dataset.set_epoch(epoch - 1)
        model.eval()
        model.reference_dense_fusion.train()
        losses = []
        started = time.time()
        for step, batch in enumerate(loader, start=1):
            image = batch["image"].to(device)
            target = batch["target"].to(device)
            reference_image = batch["reference_image"].to(device)
            reference_mask = batch["reference_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            context = (
                torch.autocast(device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else torch.autocast(device.type, enabled=False)
            )
            with context:
                logits = forward_slice(
                    model,
                    image,
                    profile["train_prompt"],
                    reference_image,
                    reference_mask,
                )
                loss = segmentation_loss(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.reference_dense_fusion.parameters(), 1.0
            )
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
            if step == 1 or step % 20 == 0:
                row = {
                    "phase": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": losses[-1],
                    "mean_loss": float(np.mean(losses[-20:])),
                    "lr": optimizer.param_groups[0]["lr"],
                    "elapsed_sec": round(time.time() - started, 2),
                    "query_file": batch["query_file"],
                    "reference_file": batch["reference_file"],
                }
                if device.type == "cuda":
                    row["cuda_peak_mib"] = round(
                        torch.cuda.max_memory_allocated(device) / 1024**2, 1
                    )
                print(json.dumps(row), flush=True)
                with metrics_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")

        rows = evaluate(model, samples, device, args.threshold)
        summary = {
            "phase": "epoch",
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            **summarize(rows),
        }
        print(json.dumps(summary), flush=True)
        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(summary) + "\n")
        with (output_dir / f"val_epoch_{epoch:02d}.jsonl").open(
            "w", encoding="utf-8"
        ) as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
        checkpoint = {
            "epoch": epoch,
            "trainable_state_dict": trainable_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "summary": summary,
            "args": vars(args),
        }
        torch.save(checkpoint, output_dir / "last.pt")
        torch.save(checkpoint, output_dir / f"epoch_{epoch:02d}.pt")
        if summary["reference_gain"] > best_gain:
            best_gain = summary["reference_gain"]
            torch.save(checkpoint, output_dir / "best_reference_gain.pt")


if __name__ == "__main__":
    main()
