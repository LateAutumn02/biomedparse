"""Stage-1 reference-prompt adaptation on the CT_Lungs dataset.

Query image/language encoders stay frozen. Training updates only the new
reference-prompt branch and optional BoltzFormer decoder adapters.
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

from src.losses.biomedparse_loss import BiomedParseLoss3DCLSConsistency  # noqa: E402
from reference_vector_index import SliceVectorIndex  # noqa: E402


DEFAULT_TRAIN_DIR = WORKSPACE / "dataset/3D_train_npz_all/CT/CT_Lungs"
DEFAULT_VAL_IMG_DIR = WORKSPACE / "dataset/3D_val_npz"
DEFAULT_VAL_GT_DIR = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"
DEFAULT_CHECKPOINT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_OUTPUT = WORKSPACE / "BiomedParse_runtime/train_outputs/reference_prompt_ct_lungs"

DATASET_PROFILES = {
    "ct_lungs": {
        "train_dir": DEFAULT_TRAIN_DIR,
        "output_dir": DEFAULT_OUTPUT,
        "val_pattern": "CT_LungMasks*.npz",
        "class_prompts": {
            1: "left lung",
            2: "right lung",
        },
    },
    "acdc": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_Heart_ACDC",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_prompt_acdc",
        "reference_index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices/MRI__MR_Heart_ACDC",
        "val_pattern": "MR_heart-ACDC*.npz",
        "class_prompts": {
            1: "right ventricle",
            2: "myocardium",
            3: "left ventricle",
        },
    },
    "brats_t1c_net_core": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1c",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_prompt_brats_t1c_net_core",
        "reference_index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices/MRI__MR_BraTS-T1c",
        "val_pattern": "MR_BraTS-T1c*.npz",
        "class_prompts": {
            1: "non-enhancing tumor core in head post-contrast T1-weighted MR",
        },
        "wrong_reference_class_ids": (2, 3, 4),
    },
}


def resize_volume(volume: np.ndarray, size: int, is_mask: bool) -> torch.Tensor:
    tensor = torch.from_numpy(volume).unsqueeze(1).float()
    mode = "nearest" if is_mask else "bilinear"
    tensor = F.interpolate(
        tensor,
        size=(size, size),
        mode=mode,
        align_corners=None if is_mask else False,
    )
    return tensor.squeeze(1)


def positive_indices(mask: np.ndarray, class_id: int) -> np.ndarray:
    return np.flatnonzero((mask == class_id).reshape(mask.shape[0], -1).any(axis=1))


def slice_window(
    image: np.ndarray,
    mask: np.ndarray,
    center: int,
    depth: int,
) -> tuple[np.ndarray, np.ndarray]:
    start = max(0, min(center - depth // 2, image.shape[0] - depth))
    end = min(image.shape[0], start + depth)
    return image[start:end], mask[start:end]


def pack_center_25d(
    image: np.ndarray,
    labels: np.ndarray,
    center: int,
) -> tuple[np.ndarray, np.ndarray]:
    previous = max(0, center - 1)
    following = min(len(image) - 1, center + 1)
    packed = np.stack(
        [image[previous], image[center], image[following]], axis=0
    )
    return packed, labels[center : center + 1]


class CTLungsReferenceDataset(Dataset):
    def __init__(
        self,
        root: Path,
        image_size: int = 320,
        query_slices: int = 2,
        length: int = 1000,
        seed: int = 42,
        class_prompts=None,
        reference_index_dir: str | Path | None = None,
        reference_top_k: int = 1,
        reference_visual_weight: float = 0.7,
        reference_dropout: float = 0.0,
        wrong_reference_prob: float = 0.0,
        wrong_reference_class_ids=(),
    ):
        self.files = sorted(root.glob("*.npz"))
        if len(self.files) < 2:
            raise ValueError(f"Need at least two CT_Lungs cases under {root}")
        self.image_size = image_size
        self.query_slices = query_slices
        self.length = length
        self.seed = seed
        self.class_prompts = dict(class_prompts or DATASET_PROFILES["ct_lungs"]["class_prompts"])
        self.reference_index = (
            SliceVectorIndex(reference_index_dir) if reference_index_dir else None
        )
        self.reference_top_k = int(reference_top_k)
        self.reference_visual_weight = float(reference_visual_weight)
        self.reference_dropout = float(reference_dropout)
        self.wrong_reference_prob = float(wrong_reference_prob)
        self.wrong_reference_class_ids = tuple(
            int(class_id) for class_id in wrong_reference_class_ids
        )
        self.epoch = 0
        if self.reference_dropout + self.wrong_reference_prob > 1.0:
            raise ValueError("Reference dropout and wrong-reference probability exceed 1")

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = random.Random(self.seed + index + self.epoch * self.length)
        query_idx = rng.randrange(len(self.files))
        class_id = rng.choice(tuple(self.class_prompts))

        query_path = self.files[query_idx]
        with np.load(query_path) as data:
            query_image = data["imgs"]
            query_labels = data["gts"]

        query_positive = positive_indices(query_labels, class_id)
        if len(query_positive) == 0:
            return self[(index + 1) % self.length]

        query_center = int(rng.choice(query_positive.tolist()))
        reference_score = None
        reference_visual_score = None
        reference_text_score = None
        reference_class_id = class_id
        reference_type_roll = rng.random()
        if reference_type_roll < self.reference_dropout:
            reference_type = "dropout"
            retrieval_class_id = class_id
        elif reference_type_roll < self.reference_dropout + self.wrong_reference_prob:
            reference_type = "wrong"
            wrong_candidates = [
                candidate
                for candidate in self.wrong_reference_class_ids
                if candidate != class_id
            ]
            if not wrong_candidates:
                wrong_candidates = [
                    candidate
                    for candidate in self.class_prompts
                    if candidate != class_id
                ]
            if not wrong_candidates:
                raise ValueError(
                    "wrong_reference_prob requires at least one negative class"
                )
            retrieval_class_id = rng.choice(wrong_candidates)
        else:
            reference_type = "correct"
            retrieval_class_id = class_id
        if self.reference_index is not None:
            try:
                query_vector = self.reference_index.vector_for(
                    query_path, query_center
                )
                query_text_vector = self.reference_index.text_vector_for_class(
                    retrieval_class_id
                )
                nearest = self.reference_index.search_joint(
                    query_vector,
                    query_text_vector,
                    exclude_file=query_path,
                    top_k=self.reference_top_k,
                    visual_weight=self.reference_visual_weight,
                )
            except (KeyError, RuntimeError):
                nearest = []
        else:
            nearest = []

        if nearest:
            selected = rng.choice(nearest)
            reference_path = Path(selected["file"])
            reference_slice = int(selected["slice_id"])
            reference_score = float(selected["score"])
            reference_visual_score = float(selected["visual_score"])
            reference_text_score = float(selected["text_score"])
            reference_class_id = int(selected["class_id"])
            with np.load(reference_path) as data:
                reference_image = data["imgs"]
                reference_labels = data["gts"]
        else:
            reference_idx = rng.randrange(len(self.files) - 1)
            if reference_idx >= query_idx:
                reference_idx += 1
            reference_path = self.files[reference_idx]
            with np.load(reference_path) as data:
                reference_image = data["imgs"]
                reference_labels = data["gts"]
            reference_positive = positive_indices(
                reference_labels, retrieval_class_id
            )
            if len(reference_positive) == 0:
                return self[(index + 1) % self.length]
            reference_slice = int(rng.choice(reference_positive.tolist()))
            reference_class_id = retrieval_class_id

        if self.query_slices == 3:
            query_image, query_labels = pack_center_25d(
                query_image, query_labels, query_center
            )
            prepacked_25d = True
        else:
            query_image, query_labels = slice_window(
                query_image, query_labels, query_center, self.query_slices
            )
            prepacked_25d = False

        query_mask = (query_labels == class_id).astype(np.float32)
        reference_mask = (
            reference_labels[reference_slice] == reference_class_id
        ).astype(np.float32)
        reference_image = reference_image[reference_slice].astype(np.float32)

        query_image = resize_volume(
            query_image.astype(np.float32), self.image_size, is_mask=False
        ).clamp(0, 255)
        query_mask = resize_volume(
            query_mask, self.image_size, is_mask=True
        )
        reference_image = resize_volume(
            reference_image[None], self.image_size, is_mask=False
        )[0]
        reference_mask = resize_volume(
            reference_mask[None], self.image_size, is_mask=True
        )[0]

        return {
            "image": query_image.to(torch.uint8),
            "mask": (query_mask > 0).to(torch.uint8),
            "reference_image": reference_image.unsqueeze(0).expand(3, -1, -1),
            "reference_mask": (reference_mask > 0).unsqueeze(0),
            "text": self.class_prompts[class_id],
            "class_id": class_id,
            "query_file": query_path.name,
            "reference_file": reference_path.name,
            "query_slice": query_center,
            "reference_slice": reference_slice,
            "reference_score": reference_score,
            "reference_visual_score": reference_visual_score,
            "reference_text_score": reference_text_score,
            "reference_class_id": reference_class_id,
            "reference_type": reference_type,
            "use_reference": reference_type != "dropout",
            "prepacked_25d": prepacked_25d,
        }


def collate_one(batch):
    item = batch[0]
    return {
        "image": item["image"].unsqueeze(0),
        "mask": item["mask"].unsqueeze(0).unsqueeze(1),
        "reference_image": item["reference_image"].unsqueeze(0),
        "reference_mask": item["reference_mask"].unsqueeze(0),
        "text": [item["text"]],
        "class_id": item["class_id"],
        "query_file": item["query_file"],
        "reference_file": item["reference_file"],
        "query_slice": item["query_slice"],
        "reference_slice": item["reference_slice"],
        "reference_score": item["reference_score"],
        "reference_class_id": item["reference_class_id"],
        "reference_type": item["reference_type"],
        "use_reference": item["use_reference"],
        "prepacked_25d": item["prepacked_25d"],
    }


def build_model(
    checkpoint: Path,
    adapter_rank: int,
    adapter_scale: float,
    train_decoder_adapters: bool,
):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(BIO_ROOT / "configs/model"),
        job_name="reference_prompt_ct_lungs",
        version_base=None,
    ):
        cfg = compose(config_name="biomedparse_3D")
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))

    predictor = model.sem_seg_head.predictor
    if train_decoder_adapters:
        predictor.enable_adapters(
            rank=adapter_rank, scale=adapter_scale, include_classifier=True
        )

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.reference_prompt_encoder.parameters():
        parameter.requires_grad = True
    if train_decoder_adapters:
        for name, parameter in predictor.named_parameters():
            if (
                "decoder_adapters" in name
                or "classifier_adapters" in name
                or name.startswith("classifier.")
                or name.startswith("mask_embed.")
            ):
                parameter.requires_grad = True
    return model


def set_stage1_train_mode(model):
    """Keep the frozen foundation model deterministic during adaptation."""
    model.eval()
    model.reference_prompt_encoder.train()
    predictor = model.sem_seg_head.predictor
    for module_name in (
        "decoder_adapters",
        "classifier_adapters",
        "classifier",
        "mask_embed",
    ):
        module = getattr(predictor, module_name, None)
        if module is not None:
            module.train()


def dice_score(logits: torch.Tensor, target: torch.Tensor, threshold: float) -> float:
    if logits.shape != target.shape:
        logits = F.interpolate(
            logits.unsqueeze(0).unsqueeze(0),
            size=target.shape,
            mode="trilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
    prediction = logits.sigmoid() > threshold
    target = target.bool()
    intersection = (prediction & target).sum().float()
    denominator = prediction.sum() + target.sum()
    return float(((2 * intersection + 1e-6) / (denominator + 1e-6)).cpu())


def load_validation_case(
    image_path: Path,
    gt_path: Path,
    class_id: int,
    image_size: int,
):
    with np.load(image_path, allow_pickle=True) as image_data:
        image = image_data["imgs"].astype(np.float32)
    with np.load(gt_path) as gt_data:
        labels = gt_data["gts"]
    mask = (labels == class_id).astype(np.float32)
    return (
        resize_volume(image, image_size, is_mask=False).clamp(0, 255),
        resize_volume(mask, image_size, is_mask=True),
    )


def evaluate(
    model,
    device,
    dataset: CTLungsReferenceDataset,
    val_img_dir: Path,
    val_gt_dir: Path,
    image_size: int,
    max_cases: int,
    slice_batch_size: int,
    threshold: float,
    class_prompts,
    val_pattern: str,
):
    validation_files = sorted(val_img_dir.glob(val_pattern))
    if max_cases > 0:
        validation_files = validation_files[:max_cases]
    references = {}
    negative_reference_ids = set(dataset.wrong_reference_class_ids)
    required_reference_ids = set(class_prompts) | negative_reference_ids
    for index in range(min(len(dataset), 1000)):
        sample = dataset[index]
        if sample["reference_type"] != "dropout":
            references.setdefault(sample["reference_class_id"], sample)
        if required_reference_ids.issubset(references):
            break
    if not set(class_prompts).issubset(references):
        raise RuntimeError("Could not construct references for all target classes")
    rows = []

    model.eval()
    with torch.inference_mode():
        for image_path in validation_files:
            gt_path = val_gt_dir / image_path.name
            if not gt_path.exists():
                continue
            for class_id, prompt in class_prompts.items():
                image, mask = load_validation_case(
                    image_path, gt_path, class_id, image_size
                )
                if not mask.any():
                    continue
                wrong_candidates = [
                    candidate
                    for candidate in references
                    if candidate != class_id
                ]
                conditions = {
                    "text_only": None,
                    "correct_reference": references[class_id],
                }
                if wrong_candidates:
                    conditions["wrong_reference"] = references[
                        wrong_candidates[0]
                    ]
                for condition, reference in conditions.items():
                    inputs = {
                        "image": image.unsqueeze(0).to(device),
                        "text": [prompt],
                    }
                    if reference is not None:
                        inputs.update(
                            {
                                "reference_image": reference["reference_image"]
                                .unsqueeze(0)
                                .to(device),
                                "reference_mask": reference["reference_mask"]
                                .unsqueeze(0)
                                .to(device),
                            }
                        )
                    output = model(
                        inputs, mode="eval", slice_batch_size=slice_batch_size
                    )["predictions"]["pred_gmasks"][0]
                    rows.append(
                        {
                            "file": image_path.name,
                            "class_id": class_id,
                            "prompt": prompt,
                            "condition": condition,
                            "dice": dice_score(output, mask.to(device), threshold),
                            "reference_file": (
                                reference["reference_file"]
                                if reference is not None
                                else ""
                            ),
                        }
                    )
    return rows


def trainable_state_dict(model):
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }


def prediction_consistency_loss(reference_output, text_output):
    reference_logits = reference_output["predictions"]["pred_gmasks"]
    text_logits = text_output["predictions"]["pred_gmasks"].detach()
    if reference_logits.shape != text_logits.shape:
        raise ValueError(
            f"Consistency shape mismatch: {reference_logits.shape} vs {text_logits.shape}"
        )
    return F.mse_loss(reference_logits.sigmoid(), text_logits.sigmoid())


def learning_rate_factor(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(step + 1, 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if name in trainable_names
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(DATASET_PROFILES), default="acdc")
    parser.add_argument("--train-dir", default="")
    parser.add_argument("--reference-index-dir", default="")
    parser.add_argument("--reference-top-k", type=int, default=1)
    parser.add_argument("--reference-visual-weight", type=float, default=0.7)
    parser.add_argument("--reference-dropout", type=float, default=0.0)
    parser.add_argument("--wrong-reference-prob", type=float, default=0.0)
    parser.add_argument("--val-img-dir", default=str(DEFAULT_VAL_IMG_DIR))
    parser.add_argument("--val-gt-dir", default=str(DEFAULT_VAL_GT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--query-slices", type=int, default=2)
    parser.add_argument("--slice-batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--reference-consistency-coeff", type=float, default=0.0)
    parser.add_argument("--adapter-rank", type=int, default=16)
    parser.add_argument("--adapter-scale", type=float, default=0.1)
    parser.add_argument("--no-decoder-adapters", action="store_true")
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--max-val-cases", type=int, default=8)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-smoke-test", action="store_true")
    args = parser.parse_args()
    if args.gradient_accumulation < 1:
        parser.error("--gradient-accumulation must be at least 1")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps cannot be negative")
    if not 0 <= args.reference_dropout <= 1:
        parser.error("--reference-dropout must be between 0 and 1")
    if not 0 <= args.wrong_reference_prob <= 1:
        parser.error("--wrong-reference-prob must be between 0 and 1")
    if args.reference_dropout + args.wrong_reference_prob > 1:
        parser.error("reference dropout + wrong-reference probability exceeds 1")
    if not 0 < args.min_lr <= args.lr:
        parser.error("--min-lr must be positive and no greater than --lr")
    profile = DATASET_PROFILES[args.profile]
    train_dir = Path(args.train_dir) if args.train_dir else Path(profile["train_dir"])
    output_dir = (
        Path(args.output_dir) if args.output_dir else Path(profile["output_dir"])
    )
    class_prompts = profile["class_prompts"]
    reference_index_dir = args.reference_index_dir
    if not reference_index_dir and profile.get("reference_index_dir"):
        profile_index = Path(profile["reference_index_dir"])
        if profile_index.exists():
            reference_index_dir = str(profile_index)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset = CTLungsReferenceDataset(
        train_dir,
        image_size=args.image_size,
        query_slices=args.query_slices,
        length=args.steps_per_epoch,
        seed=args.seed,
        class_prompts=class_prompts,
        reference_index_dir=reference_index_dir or None,
        reference_top_k=args.reference_top_k,
        reference_visual_weight=args.reference_visual_weight,
        reference_dropout=args.reference_dropout,
        wrong_reference_prob=args.wrong_reference_prob,
        wrong_reference_class_ids=profile.get("wrong_reference_class_ids", ()),
    )
    sample = dataset[0]
    if args.data_smoke_test:
        print(
            json.dumps(
                {
                    "train_cases": len(dataset.files),
                    "query_shape": list(sample["image"].shape),
                    "mask_shape": list(sample["mask"].shape),
                    "reference_image_shape": list(sample["reference_image"].shape),
                    "reference_mask_shape": list(sample["reference_mask"].shape),
                    "query_file": sample["query_file"],
                    "reference_file": sample["reference_file"],
                    "query_slice": sample["query_slice"],
                    "reference_slice": sample["reference_slice"],
                    "reference_score": sample["reference_score"],
                    "reference_visual_score": sample["reference_visual_score"],
                    "reference_text_score": sample["reference_text_score"],
                    "reference_class_id": sample["reference_class_id"],
                    "reference_type": sample["reference_type"],
                    "class_id": sample["class_id"],
                },
                ensure_ascii=False,
            )
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, ensure_ascii=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        Path(args.checkpoint),
        args.adapter_rank,
        args.adapter_scale,
        train_decoder_adapters=not args.no_decoder_adapters,
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        json.dumps(
            {
                "device": str(device),
                "train_cases": len(dataset.files),
                "params_total": total,
                "params_trainable": trainable,
                "trainable_pct": 100 * trainable / total,
            }
        ),
        flush=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_one,
    )
    loss_fn = BiomedParseLoss3DCLSConsistency(
        loss=torch.nn.BCEWithLogitsLoss(reduction="none"),
        cls_coeff=1.0,
        consistency_coeff=0.2,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    optimizer_steps_per_epoch = math.ceil(
        args.steps_per_epoch / args.gradient_accumulation
    )
    total_optimizer_steps = args.epochs * optimizer_steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: learning_rate_factor(
            step,
            total_optimizer_steps,
            args.warmup_steps,
            args.min_lr / args.lr,
        ),
    )
    autocast_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "none": None,
    }[args.amp]
    metrics_path = output_dir / "train_metrics.jsonl"
    best_dice = -1.0
    best_reference_gain = -float("inf")

    for epoch in range(1, args.epochs + 1):
        dataset.set_epoch(epoch - 1)
        set_stage1_train_mode(model)
        losses = []
        started = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            inputs = {
                "image": batch["image"].to(device),
                "text": batch["text"],
                "prepacked_25d": batch["prepacked_25d"],
            }
            if batch["use_reference"]:
                inputs.update(
                    {
                        "reference_image": batch["reference_image"].to(device),
                        "reference_mask": batch["reference_mask"].to(device),
                    }
                )
            target = batch["mask"].to(device)
            if autocast_dtype is None:
                output = model(
                    inputs, mode="train", slice_batch_size=args.slice_batch_size
                )
                loss = loss_fn(output["predictions"], target)
                if (
                    batch["use_reference"]
                    and args.reference_consistency_coeff > 0
                ):
                    with torch.no_grad():
                        text_output = model(
                            {
                                "image": inputs["image"],
                                "text": inputs["text"],
                                "prepacked_25d": inputs["prepacked_25d"],
                            },
                            mode="train",
                            slice_batch_size=args.slice_batch_size,
                        )
                    loss = loss + args.reference_consistency_coeff * (
                        prediction_consistency_loss(output, text_output)
                    )
            else:
                with torch.autocast(
                    device_type=device.type, dtype=autocast_dtype
                ):
                    output = model(
                        inputs,
                        mode="train",
                        slice_batch_size=args.slice_batch_size,
                    )
                    loss = loss_fn(output["predictions"], target)
                    if (
                        batch["use_reference"]
                        and args.reference_consistency_coeff > 0
                    ):
                        with torch.no_grad():
                            text_output = model(
                                {
                                    "image": inputs["image"],
                                    "text": inputs["text"],
                                    "prepacked_25d": inputs["prepacked_25d"],
                                },
                                mode="train",
                                slice_batch_size=args.slice_batch_size,
                            )
                        loss = loss + args.reference_consistency_coeff * (
                            prediction_consistency_loss(output, text_output)
                        )
            (loss / args.gradient_accumulation).backward()
            update_now = (
                step % args.gradient_accumulation == 0
                or step == args.steps_per_epoch
            )
            if update_now:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))

            if step == 1 or step % 20 == 0:
                memory = {}
                if device.type == "cuda":
                    memory = {
                        "cuda_allocated_mib": round(
                            torch.cuda.memory_allocated(device) / 1024**2, 1
                        ),
                        "cuda_reserved_mib": round(
                            torch.cuda.memory_reserved(device) / 1024**2, 1
                        ),
                        "cuda_peak_allocated_mib": round(
                            torch.cuda.max_memory_allocated(device) / 1024**2, 1
                        ),
                    }
                row = {
                    "phase": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": losses[-1],
                    "avg_loss": float(np.mean(losses[-20:])),
                    "query_file": batch["query_file"],
                    "reference_file": batch["reference_file"],
                    "query_slice": batch["query_slice"],
                    "reference_slice": batch["reference_slice"],
                    "reference_score": batch["reference_score"],
                    "reference_type": batch["reference_type"],
                    "reference_class_id": batch["reference_class_id"],
                    "lr": optimizer.param_groups[0]["lr"],
                    "elapsed_sec": round(time.time() - started, 3),
                    **memory,
                }
                print(json.dumps(row, ensure_ascii=False), flush=True)
                with metrics_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")

        if args.skip_validation:
            rows = []
            condition_dice = {}
            mean_dice = -float(np.mean(losses))
        else:
            rows = evaluate(
                model,
                device,
                dataset,
                Path(args.val_img_dir),
                Path(args.val_gt_dir),
                args.image_size,
                args.max_val_cases,
            args.slice_batch_size,
            args.threshold,
            class_prompts,
            profile["val_pattern"],
        )
            conditions = sorted({row["condition"] for row in rows})
            condition_dice = {
                condition: float(
                    np.mean(
                        [
                            row["dice"]
                            for row in rows
                            if row["condition"] == condition
                        ]
                    )
                )
                for condition in conditions
            }
            class_condition_dice = {
                str(class_id): {
                    condition: float(
                        np.mean(
                            [
                                row["dice"]
                                for row in rows
                                if row["class_id"] == class_id
                                and row["condition"] == condition
                            ]
                        )
                    )
                    for condition in conditions
                }
                for class_id in class_prompts
            }
            mean_dice = condition_dice["correct_reference"]
        if args.skip_validation:
            class_condition_dice = {}
        summary = {
            "phase": "epoch",
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_mean_dice": mean_dice,
            "val_predictions": len(rows),
            "val_by_condition": condition_dice,
            "val_by_class_condition": class_condition_dice,
        }
        if condition_dice:
            summary.update(
                {
                    "reference_gain": (
                        condition_dice["correct_reference"]
                        - condition_dice["text_only"]
                    ),
                    **(
                        {
                            "wrong_reference_gap": (
                                condition_dice["correct_reference"]
                                - condition_dice["wrong_reference"]
                            )
                        }
                        if "wrong_reference" in condition_dice
                        else {}
                    ),
                }
            )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(summary, ensure_ascii=False) + "\n")
        if rows:
            with (output_dir / f"val_epoch_{epoch:02d}.jsonl").open(
                "w", encoding="utf-8"
            ) as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")

        checkpoint = {
            "trainable_state_dict": trainable_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "val_mean_dice": mean_dice,
            "args": vars(args),
        }
        torch.save(checkpoint, output_dir / f"epoch_{epoch:02d}.pt")
        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(checkpoint, output_dir / "best.pt")
            torch.save(checkpoint, output_dir / "best_mean_dice.pt")
        reference_gain = summary.get("reference_gain", -float("inf"))
        if reference_gain > best_reference_gain:
            best_reference_gain = reference_gain
            torch.save(checkpoint, output_dir / "best_reference_gain.pt")
        torch.save(checkpoint, output_dir / "last.pt")


if __name__ == "__main__":
    main()
