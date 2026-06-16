"""Joint multi-dataset training for reference dense attention ablations."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


WORKSPACE = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from reference_vector_index import SliceVectorIndex  # noqa: E402
from train_reference_dense_attention_brats import (  # noqa: E402
    CHECKPOINT,
    build_model,
    forward_slice,
    load_reference,
    pack_25d,
    positive_slices,
    segmentation_loss,
    square_resize,
)


PROMPT_MAP = WORKSPACE / "dataset/CVPR25_TextSegFMData_with_class.json"
TRAIN_ROOT = WORKSPACE / "dataset/3D_train_npz"
INDEX_ROOT = WORKSPACE / "BiomedParse_runtime/reference_indices_compact"


class JointReferenceDataset(Dataset):
    def __init__(
        self,
        train_root: Path,
        index_root: Path,
        prompt_map: Path,
        image_size: int,
        length: int,
        top_k: int,
        seed: int,
        negative_slice_ratio: float,
    ):
        with prompt_map.open("r", encoding="utf-8") as file:
            raw_prompts = json.load(file)
        self.tasks = []
        self.indices = {}
        for modality_dir in sorted(train_root.iterdir()):
            if not modality_dir.is_dir():
                continue
            for dataset_dir in sorted(modality_dir.iterdir()):
                if not dataset_dir.is_dir() or dataset_dir.name not in raw_prompts:
                    continue
                index_dir = index_root / f"{modality_dir.name}__{dataset_dir.name}"
                if not (index_dir / "manifest.json").exists():
                    continue
                prompts = {
                    int(class_id): values
                    for class_id, values in raw_prompts[dataset_dir.name].items()
                    if class_id != "instance_label"
                }
                if not prompts:
                    continue
                index = SliceVectorIndex(index_dir)
                present_classes = []
                for class_id in prompts:
                    word = class_id // 64
                    bit = np.uint64(1) << np.uint64(class_id % 64)
                    if ((index.label_words[:, word] & bit) != 0).any():
                        present_classes.append(class_id)
                if not present_classes:
                    continue
                class_files = {}
                for class_id in present_classes:
                    word = class_id // 64
                    bit = np.uint64(1) << np.uint64(class_id % 64)
                    rows = np.flatnonzero(
                        (index.label_words[:, word] & bit) != 0
                    )
                    file_ids = np.unique(index.file_ids[rows])
                    class_files[class_id] = [
                        Path(index.files[int(file_id)])
                        for file_id in file_ids
                    ]
                task_id = len(self.tasks)
                self.indices[task_id] = index
                self.tasks.append(
                    {
                        "name": dataset_dir.name,
                        "root": dataset_dir,
                        "files": sorted(dataset_dir.glob("*.npz")),
                        "prompts": prompts,
                        "classes": present_classes,
                        "class_files": class_files,
                    }
                )
        if not self.tasks:
            raise RuntimeError(f"No indexed datasets found under {index_root}")
        self.image_size = int(image_size)
        self.length = int(length)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.negative_slice_ratio = float(negative_slice_ratio)
        self.epoch = 0
        self.excluded_datasets = []

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.length

    def __getitem__(self, item):
        rng = random.Random(self.seed + item + self.epoch * self.length)
        task_id = item % len(self.tasks)
        task = self.tasks[task_id]
        class_id = rng.choice(task["classes"])
        query_path = rng.choice(task["class_files"][class_id])
        with np.load(query_path) as data:
            image = data["imgs"]
            labels = data["gts"]
        positives = positive_slices(labels, class_id)
        if not len(positives):
            raise RuntimeError(
                f"Index/data mismatch for {query_path}, class {class_id}"
            )

        negative_slices = np.flatnonzero(
            ~(labels == class_id).reshape(labels.shape[0], -1).any(axis=1)
        )
        use_negative = (
            len(negative_slices)
            and rng.random() < self.negative_slice_ratio
        )
        center = int(
            rng.choice(
                negative_slices.tolist() if use_negative else positives.tolist()
            )
        )
        index = self.indices[task_id]
        retrieval_center = (
            int(rng.choice(positives.tolist())) if use_negative else center
        )
        query_vector = index.vector_for(query_path, retrieval_center)
        correct_rows = index.search(
            query_vector,
            class_id,
            exclude_file=query_path,
            top_k=self.top_k,
        )
        if not correct_rows:
            correct_rows = [
                row
                for row in index.search(
                    query_vector,
                    class_id,
                    top_k=self.top_k + 1,
                )
                if not (
                    Path(row["file"]).resolve() == query_path.resolve()
                    and int(row["slice_id"]) == center
                )
            ][: self.top_k]
        if not correct_rows:
            raise RuntimeError(
                f"No reference candidate for {query_path}, class {class_id}"
            )
        correct_row = rng.choice(correct_rows)

        wrong_classes = [
            candidate for candidate in task["classes"] if candidate != class_id
        ]
        wrong_row = None
        wrong_class_id = 0
        if wrong_classes:
            wrong_class_id = rng.choice(wrong_classes)
            wrong_rows = index.search(
                query_vector,
                wrong_class_id,
                exclude_file=query_path,
                top_k=self.top_k,
            )
            if wrong_rows:
                wrong_row = rng.choice(wrong_rows)

        query = square_resize(
            pack_25d(image, center).astype(np.float32),
            self.image_size,
            False,
        ).clamp(0, 255).to(torch.uint8)
        target = square_resize(
            (labels[center] == class_id).astype(np.float32),
            self.image_size,
            True,
        ).to(torch.float32)
        correct_image, correct_mask = load_reference(
            correct_row, class_id, self.image_size
        )
        if wrong_row is None:
            wrong_image = correct_image
            wrong_mask = torch.zeros_like(correct_mask)
        else:
            wrong_image, wrong_mask = load_reference(
                wrong_row, wrong_class_id, self.image_size
            )
        prompt = rng.choice(task["prompts"][class_id])
        return {
            "image": query,
            "target": target,
            "correct_image": correct_image,
            "correct_mask": correct_mask.float(),
            "wrong_image": wrong_image,
            "wrong_mask": wrong_mask.float(),
            "prompt": prompt,
            "dataset": task["name"],
            "class_id": class_id,
            "wrong_class_id": wrong_class_id,
            "has_target": float(not use_negative),
        }


def collate_batch(batch):
    tensor_keys = (
        "image",
        "target",
        "correct_image",
        "correct_mask",
        "wrong_image",
        "wrong_mask",
    )
    collated = {
        key: torch.stack([sample[key] for sample in batch])
        for key in tensor_keys
    }
    for key in ("prompt", "dataset", "class_id", "wrong_class_id"):
        collated[key] = [sample[key] for sample in batch]
    collated["has_target"] = torch.tensor(
        [sample["has_target"] for sample in batch], dtype=torch.float32
    )
    return collated


def prediction_consistency(reference_logits, text_logits):
    return F.mse_loss(
        reference_logits.sigmoid(), text_logits.detach().sigmoid()
    )


def per_sample_segmentation_loss(logits, target):
    if logits.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, logits.shape[-2:], mode="nearest")
    bce = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    ).flatten(1).mean(dim=1)
    probability = logits.sigmoid()
    intersection = (probability * target).flatten(1).sum(dim=1)
    denominator = (
        probability.flatten(1).sum(dim=1)
        + target.flatten(1).sum(dim=1)
    )
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    return bce + dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=("a", "b", "c", "full"), required=True
    )
    parser.add_argument("--train-root", default=str(TRAIN_ROOT))
    parser.add_argument("--index-root", default=str(INDEX_ROOT))
    parser.add_argument("--prompt-map", default=str(PROMPT_MAP))
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batches-per-epoch", type=int, default=30)
    parser.add_argument("--samples-per-dataset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--reference-grid", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--rank-weight", type=float, default=0.2)
    parser.add_argument("--consistency-weight", type=float, default=0.5)
    parser.add_argument("--text-loss-weight", type=float, default=0.5)
    parser.add_argument("--rank-margin", type=float, default=0.2)
    parser.add_argument("--counterfactual-weight", type=float, default=0.5)
    parser.add_argument("--counterfactual-margin", type=float, default=0.15)
    parser.add_argument("--decoder-lr", type=float, default=2e-5)
    parser.add_argument("--negative-slice-ratio", type=float, default=0.2)
    parser.add_argument("--existence-weight", type=float, default=0.1)
    parser.add_argument(
        "--reference-output-init-std", type=float, default=0.01
    )
    parser.add_argument("--reference-feature-ratio", type=float, default=0.25)
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_length = args.batches_per_epoch * args.batch_size
    dataset = JointReferenceDataset(
        Path(args.train_root),
        Path(args.index_root),
        Path(args.prompt_map),
        args.image_size,
        initial_length,
        args.retrieval_top_k,
        args.seed,
        args.negative_slice_ratio,
    )
    if args.samples_per_dataset > 0:
        dataset.length = args.samples_per_dataset * len(dataset.tasks)
        args.batches_per_epoch = math.ceil(
            dataset.length / args.batch_size
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )
    use_gate = args.variant in ("b", "c")
    train_adapters = args.variant == "c"
    train_full_head = args.variant == "full"
    device = torch.device(args.device)
    model = build_model(
        Path(args.checkpoint),
        args.hidden_dim,
        args.attention_heads,
        args.reference_grid,
        use_gate=use_gate,
        train_decoder_adapters=train_adapters,
        adapter_rank=args.adapter_rank,
        train_full_segmentation_head=train_full_head,
        reference_output_init_std=(
            args.reference_output_init_std if train_full_head else 0.0
        ),
        reference_feature_ratio=(
            args.reference_feature_ratio if train_full_head else 0.0
        ),
    ).to(device)
    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    parameters = [parameter for _, parameter in named_parameters]
    if train_full_head:
        fusion_parameters = [
            parameter
            for name, parameter in named_parameters
            if name.startswith("reference_dense_fusion.")
        ]
        segmentation_parameters = [
            parameter
            for name, parameter in named_parameters
            if not name.startswith("reference_dense_fusion.")
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": fusion_parameters, "lr": args.lr},
                {"params": segmentation_parameters, "lr": args.decoder_lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            parameters, lr=args.lr, weight_decay=args.weight_decay
        )
    total_updates = math.ceil(
        args.epochs * args.batches_per_epoch / args.gradient_accumulation
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_updates, 1), eta_min=args.lr * 0.05
    )
    config = {
        **vars(args),
        "datasets": [task["name"] for task in dataset.tasks],
        "num_datasets": len(dataset.tasks),
        "trainable_params": sum(p.numel() for p in parameters),
        "effective_batch_size": (
            args.batch_size * args.gradient_accumulation
        ),
        "sampling": "dataset-balanced round-robin, random class/file/slice",
        "trainable_tensors": len(named_parameters),
        "frozen_encoders": [
            "backbone",
            "sem_seg_head.predictor.language_encoder",
        ],
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(json.dumps(config), flush=True)

    metrics_path = output_dir / "metrics.jsonl"
    optimizer.zero_grad(set_to_none=True)
    update_count = 0
    for epoch in range(1, args.epochs + 1):
        dataset.set_epoch(epoch - 1)
        model.eval()
        model.reference_dense_fusion.train()
        if train_full_head:
            model.sem_seg_head.pixel_decoder.train()
            model.sem_seg_head.predictor.train()
            model.sem_seg_head.predictor.language_encoder.eval()
        losses = []
        started = time.time()
        for batch_index, batch in enumerate(loader, start=1):
            image = batch["image"].to(device)
            target = batch["target"].to(device)
            correct_image = batch["correct_image"].to(device)
            correct_mask = batch["correct_mask"].to(device)
            wrong_image = batch["wrong_image"].to(device)
            wrong_mask = batch["wrong_mask"].to(device)
            has_target = batch["has_target"].to(device)
            prompts = batch["prompt"]
            with torch.autocast(device.type, dtype=torch.bfloat16):
                correct_output = model(
                    {
                        "image": image,
                        "text": prompts,
                        "prepacked_25d": True,
                        "prompt_eval": True,
                        "reference_image": correct_image,
                        "reference_mask": correct_mask,
                    },
                    mode="train",
                    slice_batch_size=args.batch_size,
                )
                correct_logits = correct_output["predictions"][
                    "pred_gmasks"
                ][:, 0, 0].unsqueeze(1)
                correct_existence = correct_output["predictions"][
                    "object_existence"
                ][:, 0, 0]
                loss_seg = segmentation_loss(correct_logits, target)
                existence_loss = F.binary_cross_entropy_with_logits(
                    correct_existence, has_target
                )
                loss = loss_seg + args.existence_weight * existence_loss
                rank_loss = torch.zeros((), device=device)
                consistency_loss = torch.zeros((), device=device)
                text_loss = torch.zeros((), device=device)
                counterfactual_loss = torch.zeros((), device=device)
                reference_effect = torch.zeros((), device=device)
                correct_wrong_effect = torch.zeros((), device=device)
                if args.variant in ("b", "c", "full"):
                    text_output = model(
                        {
                            "image": image,
                            "text": prompts,
                            "prepacked_25d": True,
                            "prompt_eval": True,
                        },
                        mode="train",
                        slice_batch_size=args.batch_size,
                    )
                    text_logits = text_output["predictions"][
                        "pred_gmasks"
                    ][:, 0, 0].unsqueeze(1)
                    text_existence = text_output["predictions"][
                        "object_existence"
                    ][:, 0, 0]
                    wrong_output = model(
                        {
                            "image": image,
                            "text": prompts,
                            "prepacked_25d": True,
                            "prompt_eval": True,
                            "reference_image": wrong_image,
                            "reference_mask": wrong_mask,
                        },
                        mode="train",
                        slice_batch_size=args.batch_size,
                    )
                    wrong_logits = wrong_output["predictions"][
                        "pred_gmasks"
                    ][:, 0, 0].unsqueeze(1)
                    positive_similarity = correct_output["predictions"][
                        "reference_similarity"
                    ]
                    negative_similarity = wrong_output["predictions"][
                        "reference_similarity"
                    ]
                    rank_loss = F.relu(
                        args.rank_margin
                        - positive_similarity
                        + negative_similarity
                    ).mean()
                    consistency_loss = prediction_consistency(
                        wrong_logits, text_logits
                    )
                    if train_full_head:
                        correct_per_sample = per_sample_segmentation_loss(
                            correct_logits, target
                        )
                        wrong_per_sample = per_sample_segmentation_loss(
                            wrong_logits, target
                        )
                        counterfactual_loss = F.relu(
                            args.counterfactual_margin
                            + correct_per_sample
                            - wrong_per_sample
                        )
                        positive_count = has_target.sum().clamp_min(1.0)
                        counterfactual_loss = (
                            counterfactual_loss * has_target
                        ).sum() / positive_count
                        text_loss = segmentation_loss(text_logits, target)
                        text_existence_loss = (
                            F.binary_cross_entropy_with_logits(
                                text_existence, has_target
                            )
                        )
                        loss = (
                            loss
                            + args.rank_weight * rank_loss
                            + args.counterfactual_weight
                            * counterfactual_loss
                            + args.text_loss_weight * text_loss
                            + args.existence_weight
                            * text_existence_loss
                        )
                    else:
                        loss = (
                            loss
                            + args.rank_weight * rank_loss
                            + args.consistency_weight * consistency_loss
                        )
                    with torch.no_grad():
                        correct_probability = correct_logits.sigmoid()
                        reference_effect = (
                            correct_probability - text_logits.sigmoid()
                        ).abs().mean()
                        correct_wrong_effect = (
                            correct_probability - wrong_logits.sigmoid()
                        ).abs().mean()
                    if args.variant == "c":
                        text_loss = segmentation_loss(text_logits, target)
                        loss = loss + args.text_loss_weight * text_loss
            (loss / args.gradient_accumulation).backward()
            losses.append(float(loss.detach().cpu()))
            if (
                batch_index % args.gradient_accumulation == 0
                or batch_index == len(loader)
            ):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_count += 1
            row = {
                "phase": "train",
                "epoch": epoch,
                "batch": batch_index,
                "optimizer_updates": update_count,
                "loss": float(loss.detach().cpu()),
                "seg_loss": float(loss_seg.detach().cpu()),
                "existence_loss": float(existence_loss.detach().cpu()),
                "rank_loss": float(rank_loss.detach().cpu()),
                "consistency_loss": float(consistency_loss.detach().cpu()),
                "text_loss": float(text_loss.detach().cpu()),
                "counterfactual_loss": float(
                    counterfactual_loss.detach().cpu()
                ),
                "reference_effect_l1": float(
                    reference_effect.detach().cpu()
                ),
                "correct_wrong_effect_l1": float(
                    correct_wrong_effect.detach().cpu()
                ),
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_sec": round(time.time() - started, 2),
            }
            if device.type == "cuda":
                row["cuda_peak_mib"] = round(
                    torch.cuda.max_memory_allocated(device) / 1024**2, 1
                )
            print(json.dumps(row), flush=True)
            with metrics_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")

        state = {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
            if name in {
                parameter_name
                for parameter_name, parameter in model.named_parameters()
                if parameter.requires_grad
            }
        }
        checkpoint = {
            "epoch": epoch,
            "trainable_state_dict": state,
            "mean_loss": float(np.mean(losses)),
            "config": config,
        }
        torch.save(checkpoint, output_dir / f"epoch_{epoch:02d}.pt")
        resume_checkpoint = dict(checkpoint)
        resume_checkpoint["optimizer"] = optimizer.state_dict()
        resume_checkpoint["scheduler"] = scheduler.state_dict()
        torch.save(resume_checkpoint, output_dir / "last.pt")


if __name__ == "__main__":
    main()
