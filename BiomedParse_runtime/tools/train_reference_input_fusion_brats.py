"""Input-level reference fusion finetuning on one low/mid Dice dataset.

This baseline treats a retrieved reference slice as one of the 2.5D input
channels. It does not add a reference encoder or attention module. The default
target is MR_BraTS-T1c enhancing tissue, whose survey Dice is about 0.74.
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
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(BIO_ROOT))
sys.path.insert(0, str(TOOLS))

from reference_vector_index import SliceVectorIndex  # noqa: E402
from train_reference_dense_attention_brats import (  # noqa: E402
    CHECKPOINT,
    pack_25d,
    positive_slices,
    square_resize,
)


PROMPT_MAP = WORKSPACE / "dataset/CVPR25_TextSegFMData_with_class.json"
VAL_IMAGE_DIR = WORKSPACE / "dataset/3D_val_npz"
VAL_GT_DIR = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"


PROFILES = {
    "brats_t2w_core": {
        "dataset": "MR_BraTS-T2w",
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T2w",
        "index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T2w",
        "val_pattern": "MR_BraTS-T2w*.npz",
        "class_id": 1,
        "wrong_class_id": 2,
        "survey_dice": 0.319731,
        "name": "non-enhancing tumor core",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_input_fusion_brats_t2w_core_20260617",
    },
    "brats_t1n_core": {
        "dataset": "MR_BraTS-T1n",
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1n",
        "index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T1n",
        "val_pattern": "MR_BraTS-T1n*.npz",
        "class_id": 1,
        "wrong_class_id": 2,
        "survey_dice": 0.321620,
        "name": "non-enhancing tumor core",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_input_fusion_brats_t1n_core_20260617",
    },
    "brats_t2f_core": {
        "dataset": "MR_BraTS-T2f",
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T2f",
        "index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T2f",
        "val_pattern": "MR_BraTS-T2f*.npz",
        "class_id": 1,
        "wrong_class_id": 2,
        "survey_dice": 0.354890,
        "name": "non-enhancing tumor core",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_input_fusion_brats_t2f_core_20260617",
    },
    "brats_t2f_enhancing": {
        "dataset": "MR_BraTS-T2f",
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T2f",
        "index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T2f",
        "val_pattern": "MR_BraTS-T2f*.npz",
        "class_id": 3,
        "wrong_class_id": 2,
        "survey_dice": 0.520694,
        "name": "enhancing tissue",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_input_fusion_brats_t2f_enhancing_20260617",
    },
    "brats_t1n_enhancing": {
        "dataset": "MR_BraTS-T1n",
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1n",
        "index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T1n",
        "val_pattern": "MR_BraTS-T1n*.npz",
        "class_id": 3,
        "wrong_class_id": 2,
        "survey_dice": 0.533330,
        "name": "enhancing tissue",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_input_fusion_brats_t1n_enhancing_20260617",
    },
    "brats_t1c_enhancing": {
        "dataset": "MR_BraTS-T1c",
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1c",
        "index_dir": WORKSPACE
        / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T1c",
        "val_pattern": "MR_BraTS-T1c*.npz",
        "class_id": 3,
        "wrong_class_id": 2,
        "survey_dice": 0.742635,
        "name": "enhancing tissue",
        "output_dir": WORKSPACE
        / "BiomedParse_runtime/train_outputs/reference_input_fusion_brats_t1c_enhancing_20260616",
    },
}


def load_prompt_map(path: Path, dataset_name: str, class_id: int) -> list[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    prompts = raw[dataset_name][str(class_id)]
    return [str(prompt) for prompt in prompts if str(prompt).strip()]


def build_model(checkpoint: Path, train_mode: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(BIO_ROOT / "configs/model"),
        job_name="reference_input_fusion",
        version_base=None,
    ):
        cfg = compose(config_name="biomedparse_3D")
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    model.reference_prompt_encoder = None
    model.reference_dense_fusion = None

    for parameter in model.parameters():
        parameter.requires_grad = False

    if train_mode == "head":
        train_modules = (
            model.sem_seg_head.pixel_decoder,
            model.sem_seg_head.predictor,
        )
        for module in train_modules:
            for parameter in module.parameters():
                parameter.requires_grad = True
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
    elif train_mode == "adapters":
        model.sem_seg_head.predictor.enable_adapters(
            rank=8, scale=0.1, include_classifier=False
        )
        for name, parameter in model.sem_seg_head.predictor.named_parameters():
            if "decoder_adapters" in name:
                parameter.requires_grad = True
        for module_name in ("output_deconv", "layer_norm", "output_conv", "output_conv2"):
            module = getattr(model, module_name, None)
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad = True
    else:
        raise ValueError(f"Unknown train_mode: {train_mode}")

    for module in model.modules():
        if hasattr(module, "boltzmann_sampling") and isinstance(
            module.boltzmann_sampling, dict
        ):
            module.boltzmann_sampling = dict(module.boltzmann_sampling)
            module.boltzmann_sampling["do_boltzmann"] = False
    return model


def normalize_reference_channel(
    reference_image: np.ndarray,
    reference_mask: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "raw":
        return reference_image.astype(np.float32)
    if mode == "masked":
        image = reference_image.astype(np.float32)
        mask = reference_mask.astype(bool)
        if not mask.any():
            return np.zeros_like(image, dtype=np.float32)
        fill = float(np.median(image))
        output = np.full_like(image, fill, dtype=np.float32)
        output[mask] = image[mask]
        return output
    if mode == "mask":
        return reference_mask.astype(np.float32) * 255.0
    raise ValueError(f"Unknown fusion mode: {mode}")


def make_input_level_image(
    query_volume: np.ndarray,
    query_center: int,
    reference_volume: np.ndarray | None,
    reference_labels: np.ndarray | None,
    reference_center: int | None,
    reference_class_id: int,
    image_size: int,
    fusion_mode: str,
    reference_alpha: float = 1.0,
) -> torch.Tensor:
    query_pack = pack_25d(query_volume, query_center).astype(np.float32)
    if fusion_mode == "text_only":
        fused = query_pack
    else:
        assert reference_volume is not None
        assert reference_labels is not None
        assert reference_center is not None
        reference_slice = reference_volume[reference_center].astype(np.float32)
        reference_mask = reference_labels[reference_center] == reference_class_id
        reference_channel = normalize_reference_channel(
            reference_slice, reference_mask, fusion_mode
        )
        if reference_alpha < 1.0:
            reference_channel = (
                reference_alpha * reference_channel
                + (1.0 - reference_alpha) * query_pack[0]
            )
        fused = np.stack(
            [reference_channel, query_pack[1], query_pack[2]], axis=0
        )
    return square_resize(fused, image_size, False).clamp(0, 255).to(torch.uint8)


def load_reference_npz(row: dict) -> tuple[np.ndarray, np.ndarray, int]:
    with np.load(row["file"]) as data:
        return data["imgs"], data["gts"], int(row["slice_id"])


class InputFusionDataset(Dataset):
    def __init__(
        self,
        train_dir: Path,
        index: SliceVectorIndex,
        prompts: list[str],
        class_id: int,
        wrong_class_id: int,
        image_size: int,
        length: int,
        retrieval_top_k: int,
        reference_mode: str,
        reference_alpha: float,
        seed: int,
    ):
        train_dir = train_dir.resolve()
        indexed_files = [
            Path(path)
            for path in index.files
            if Path(path).parent.resolve() == train_dir
        ]
        self.files = sorted(indexed_files)
        if not self.files:
            # Fall back to the directory content for older full indices whose
            # file paths may not share the same absolute prefix.
            indexed_names = {Path(path).name for path in index.files}
            self.files = sorted(
                path
                for path in train_dir.glob("*.npz")
                if path.name in indexed_names
            )
        if not self.files:
            raise RuntimeError(
                f"No indexed npz files under {train_dir}; rebuild the index or use a matching train root"
            )
        self.index = index
        self.prompts = prompts
        self.class_id = int(class_id)
        self.wrong_class_id = int(wrong_class_id)
        self.image_size = int(image_size)
        self.length = int(length)
        self.retrieval_top_k = int(retrieval_top_k)
        self.reference_mode = reference_mode
        self.reference_alpha = float(reference_alpha)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.length

    def _sample_positive_case(self, rng: random.Random):
        for _ in range(50):
            path = rng.choice(self.files)
            with np.load(path) as data:
                image = data["imgs"]
                labels = data["gts"]
            positives = positive_slices(labels, self.class_id)
            if len(positives):
                return path, image, labels, positives
        raise RuntimeError("Could not sample a positive training case")

    def __getitem__(self, item: int):
        rng = random.Random(self.seed + self.epoch * self.length + item)
        query_path, query_image, query_labels, positives = self._sample_positive_case(rng)
        center = int(rng.choice(positives.tolist()))
        query_vector = self.index.vector_for(query_path, center)

        correct_rows = self.index.search(
            query_vector,
            self.class_id,
            exclude_file=query_path,
            top_k=self.retrieval_top_k,
        )
        if not correct_rows:
            correct_rows = self.index.search(
                query_vector,
                self.class_id,
                top_k=self.retrieval_top_k,
            )
        wrong_rows = self.index.search(
            query_vector,
            self.wrong_class_id,
            exclude_file=query_path,
            top_k=self.retrieval_top_k,
        )
        if not correct_rows:
            raise RuntimeError(f"No correct reference for {query_path}")
        correct_row = rng.choice(correct_rows)
        wrong_row = rng.choice(wrong_rows) if wrong_rows else correct_row

        correct_image, correct_labels, correct_center = load_reference_npz(correct_row)
        wrong_image, wrong_labels, wrong_center = load_reference_npz(wrong_row)
        target = square_resize(
            (query_labels[center] == self.class_id).astype(np.float32),
            self.image_size,
            True,
        ).to(torch.float32)
        text_image = make_input_level_image(
            query_image,
            center,
            None,
            None,
            None,
            self.class_id,
            self.image_size,
            "text_only",
            1.0,
        )
        correct_input = make_input_level_image(
            query_image,
            center,
            correct_image,
            correct_labels,
            correct_center,
            self.class_id,
            self.image_size,
            self.reference_mode,
            self.reference_alpha,
        )
        wrong_input = make_input_level_image(
            query_image,
            center,
            wrong_image,
            wrong_labels,
            wrong_center,
            self.wrong_class_id,
            self.image_size,
            self.reference_mode,
            self.reference_alpha,
        )
        return {
            "text_image": text_image,
            "correct_image": correct_input,
            "wrong_image": wrong_input,
            "target": target,
            "prompt": rng.choice(self.prompts),
            "query_file": query_path.name,
            "query_slice": center,
            "correct_file": Path(correct_row["file"]).name,
            "correct_slice": int(correct_row["slice_id"]),
            "correct_score": float(correct_row["score"]),
            "wrong_file": Path(wrong_row["file"]).name,
            "wrong_slice": int(wrong_row["slice_id"]),
            "wrong_score": float(wrong_row["score"]),
        }


def collate_batch(batch):
    tensors = ("text_image", "correct_image", "wrong_image", "target")
    output = {key: torch.stack([sample[key] for sample in batch]) for key in tensors}
    for key in (
        "prompt",
        "query_file",
        "query_slice",
        "correct_file",
        "correct_slice",
        "correct_score",
        "wrong_file",
        "wrong_slice",
        "wrong_score",
    ):
        output[key] = [sample[key] for sample in batch]
    return output


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor):
    if logits.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, logits.shape[-2:], mode="nearest")
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    intersection = (probability * target).flatten(1).sum(dim=1)
    denominator = probability.flatten(1).sum(dim=1) + target.flatten(1).sum(dim=1)
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    return bce + dice_loss.mean()


def forward_prepacked(
    model,
    image: torch.Tensor,
    prompts: list[str],
    slice_batch_size: int,
):
    output = model(
        {
            "image": image,
            "text": prompts,
            "prepacked_25d": True,
            "prompt_eval": True,
        },
        mode="train",
        slice_batch_size=slice_batch_size,
    )
    return output["predictions"]["pred_gmasks"][:, 0, 0].unsqueeze(1)


def metric_from_logits(logits: torch.Tensor, target: torch.Tensor, threshold: float):
    if logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(
            logits, target.shape[-2:], mode="bilinear", align_corners=False
        )
    pred = logits.sigmoid() > threshold
    target_bool = target.bool()
    tp = (pred & target_bool).flatten(1).sum(dim=1).float()
    fp = (pred & ~target_bool).flatten(1).sum(dim=1).float()
    fn = (~pred & target_bool).flatten(1).sum(dim=1).float()
    dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    f1 = (2 * precision * recall + 1e-6) / (precision + recall + 1e-6)
    return dice, precision, recall, f1


def retrieval_vector(model, image: np.ndarray, center: int, device: torch.device):
    packed = square_resize(pack_25d(image, center).astype(np.float32), 224, False)
    normalized = (packed.unsqueeze(0).to(device) - model.pixel_mean.mean()) / model.pixel_std.mean()
    with torch.inference_mode():
        feature = model.backbone(normalized)["res5"].mean(dim=(2, 3))
        feature = F.normalize(feature.float(), dim=1)
    return feature[0].cpu().numpy()


def build_validation_samples(
    model,
    index: SliceVectorIndex,
    prompts: list[str],
    val_pattern: str,
    class_id: int,
    wrong_class_id: int,
    image_size: int,
    reference_mode: str,
    reference_alpha: float,
    max_cases: int,
    device: torch.device,
):
    samples = []
    for image_path in sorted(VAL_IMAGE_DIR.glob(val_pattern)):
        gt_path = VAL_GT_DIR / image_path.name
        if not gt_path.exists():
            continue
        with np.load(image_path, allow_pickle=True) as data:
            image = data["imgs"]
            text_prompts = data.get("text_prompts")
            if text_prompts is not None:
                prompt_map = text_prompts.item()
                prompt = prompt_map.get(str(class_id), prompts[0])
            else:
                prompt = prompts[0]
        with np.load(gt_path) as data:
            labels = data["gts"]
        positives = positive_slices(labels, class_id)
        if not len(positives):
            continue
        areas = np.asarray([(labels[z] == class_id).sum() for z in positives])
        center = int(positives[int(areas.argmax())])
        query_vector = retrieval_vector(model, image, center, device)
        correct = index.search(query_vector, class_id, top_k=1)
        wrong = index.search(query_vector, wrong_class_id, top_k=1)
        if not correct:
            continue
        correct_image, correct_labels, correct_center = load_reference_npz(correct[0])
        if wrong:
            wrong_image, wrong_labels, wrong_center = load_reference_npz(wrong[0])
            wrong_row = wrong[0]
        else:
            wrong_image, wrong_labels, wrong_center = correct_image, correct_labels, correct_center
            wrong_row = correct[0]
        target = square_resize(
            (labels[center] == class_id).astype(np.float32), image_size, True
        ).to(torch.float32)
        samples.append(
            {
                "file": image_path.name,
                "slice": center,
                "prompt": prompt,
                "target": target,
                "text_image": make_input_level_image(
                    image, center, None, None, None, class_id, image_size, "text_only", 1.0
                ),
                "correct_image": make_input_level_image(
                    image,
                    center,
                    correct_image,
                    correct_labels,
                    correct_center,
                    class_id,
                    image_size,
                    reference_mode,
                    reference_alpha,
                ),
                "wrong_image": make_input_level_image(
                    image,
                    center,
                    wrong_image,
                    wrong_labels,
                    wrong_center,
                    wrong_class_id,
                    image_size,
                    reference_mode,
                    reference_alpha,
                ),
                "correct_file": Path(correct[0]["file"]).name,
                "correct_slice": int(correct[0]["slice_id"]),
                "correct_score": float(correct[0]["score"]),
                "wrong_file": Path(wrong_row["file"]).name,
                "wrong_slice": int(wrong_row["slice_id"]),
                "wrong_score": float(wrong_row["score"]),
            }
        )
        if max_cases > 0 and len(samples) >= max_cases:
            break
    return samples


def evaluate(model, samples, device, threshold: float, batch_size: int):
    model.eval()
    rows = []
    conditions = ("text_only", "correct_reference", "wrong_reference")
    key_by_condition = {
        "text_only": "text_image",
        "correct_reference": "correct_image",
        "wrong_reference": "wrong_image",
    }
    with torch.inference_mode():
        for condition in conditions:
            for start in range(0, len(samples), batch_size):
                chunk = samples[start : start + batch_size]
                image = torch.stack([sample[key_by_condition[condition]] for sample in chunk]).to(device)
                target = torch.stack([sample["target"] for sample in chunk]).to(device)
                prompts = [sample["prompt"] for sample in chunk]
                logits = forward_prepacked(model, image, prompts, image.shape[0])
                dice, precision, recall, f1 = metric_from_logits(logits, target, threshold)
                for local_id, sample in enumerate(chunk):
                    rows.append(
                        {
                            "file": sample["file"],
                            "slice": sample["slice"],
                            "condition": condition,
                            "dice": float(dice[local_id].cpu()),
                            "precision": float(precision[local_id].cpu()),
                            "recall": float(recall[local_id].cpu()),
                            "f1": float(f1[local_id].cpu()),
                            "reference_file": sample["correct_file"]
                            if condition == "correct_reference"
                            else sample["wrong_file"]
                            if condition == "wrong_reference"
                            else "",
                            "reference_slice": sample["correct_slice"]
                            if condition == "correct_reference"
                            else sample["wrong_slice"]
                            if condition == "wrong_reference"
                            else -1,
                        }
                    )
    return rows


def summarize(rows):
    conditions = sorted({row["condition"] for row in rows})
    by_condition = {}
    for condition in conditions:
        subset = [row for row in rows if row["condition"] == condition]
        by_condition[condition] = {
            metric: float(np.mean([row[metric] for row in subset]))
            for metric in ("dice", "precision", "recall", "f1")
        }
    return {
        "by_condition": by_condition,
        "dice_gain": by_condition["correct_reference"]["dice"]
        - by_condition["text_only"]["dice"],
        "f1_gain": by_condition["correct_reference"]["f1"]
        - by_condition["text_only"]["f1"],
        "correct_wrong_dice_gap": by_condition["correct_reference"]["dice"]
        - by_condition["wrong_reference"]["dice"],
        "correct_wrong_f1_gap": by_condition["correct_reference"]["f1"]
        - by_condition["wrong_reference"]["f1"],
    }


def trainable_state_dict(model):
    names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in names
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="brats_t1c_enhancing")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--prompt-map", default=str(PROMPT_MAP))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--reference-mode", choices=("raw", "masked", "mask"), default="masked")
    parser.add_argument("--reference-alpha", type=float, default=1.0)
    parser.add_argument("--train-mode", choices=("head", "adapters"), default="head")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--text-loss-weight", type=float, default=0.35)
    parser.add_argument("--wrong-consistency-weight", type=float, default=0.25)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-val-cases", type=int, default=64)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-smoke-test", action="store_true")
    args = parser.parse_args()

    profile = PROFILES[args.profile]
    output_dir = Path(args.output_dir) if args.output_dir else Path(profile["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    prompts = load_prompt_map(
        args.prompt_map and Path(args.prompt_map),
        profile["dataset"],
        profile["class_id"],
    )
    index = SliceVectorIndex(profile["index_dir"])
    dataset = InputFusionDataset(
        profile["train_dir"],
        index,
        prompts,
        profile["class_id"],
        profile["wrong_class_id"],
        args.image_size,
        args.steps_per_epoch * args.batch_size,
        args.retrieval_top_k,
        args.reference_mode,
        args.reference_alpha,
        args.seed,
    )
    if args.data_smoke_test:
        sample = dataset[0]
        print(json.dumps({k: list(v.shape) if torch.is_tensor(v) else v for k, v in sample.items()}))
        return

    device = torch.device(args.device)
    model = build_model(Path(args.checkpoint), args.train_mode).to(device)
    trainable_params = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    config = {
        **vars(args),
        "resolved_profile": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in profile.items()
        },
        "target_dataset": profile["dataset"],
        "target_class_id": profile["class_id"],
        "target_name": profile["name"],
        "survey_dice": profile["survey_dice"],
        "method": (
            "input-level 2.5D replacement: [z-1,z,z+1] -> "
            f"[alpha*reference_{args.reference_mode}+(1-alpha)*z-1,z,z+1]"
        ),
        "frozen": ["backbone/image encoder", "language encoder"],
        "trainable_params": int(sum(p.numel() for p in trainable_params)),
        "effective_batch_size": args.batch_size * args.gradient_accumulation,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)

    metrics_path = output_dir / "metrics.jsonl"
    validation_samples = []
    if not args.skip_baseline:
        validation_samples = build_validation_samples(
            model,
            index,
            prompts,
            profile["val_pattern"],
            profile["class_id"],
            profile["wrong_class_id"],
            args.image_size,
            args.reference_mode,
            args.reference_alpha,
            args.max_val_cases,
            device,
        )
        if not validation_samples:
            raise RuntimeError("No validation samples found")
        print(json.dumps({"validation_samples": len(validation_samples)}), flush=True)
        baseline_rows = evaluate(
            model, validation_samples, device, args.threshold, args.eval_batch_size
        )
        baseline_summary = {"phase": "baseline", **summarize(baseline_rows)}
        print(json.dumps(baseline_summary), flush=True)
        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(baseline_summary) + "\n")
        with (output_dir / "val_baseline.jsonl").open("w", encoding="utf-8") as file:
            for row in baseline_rows:
                file.write(json.dumps(row) + "\n")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_updates = math.ceil(args.epochs * len(loader) / args.gradient_accumulation)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_updates, 1), eta_min=args.lr * 0.05
    )
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    best_gain = -float("inf")
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        dataset.set_epoch(epoch - 1)
        model.eval()
        model.sem_seg_head.pixel_decoder.train()
        model.sem_seg_head.predictor.train()
        model.sem_seg_head.predictor.language_encoder.eval()
        for module_name in ("output_deconv", "layer_norm", "output_conv", "output_conv2"):
            module = getattr(model, module_name, None)
            if module is not None:
                module.train()
        losses = []
        started = time.time()
        for batch_id, batch in enumerate(loader, start=1):
            text_image = batch["text_image"].to(device, non_blocking=True)
            correct_image = batch["correct_image"].to(device, non_blocking=True)
            wrong_image = batch["wrong_image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            prompts_batch = batch["prompt"]
            context = (
                torch.autocast(device.type, dtype=amp_dtype)
                if amp_dtype is not None and device.type == "cuda"
                else torch.autocast(device.type, enabled=False)
            )
            with context:
                correct_logits = forward_prepacked(
                    model, correct_image, prompts_batch, args.batch_size
                )
                correct_loss = segmentation_loss(correct_logits, target)
            (correct_loss / args.gradient_accumulation).backward()
            del correct_logits

            with context:
                text_logits = forward_prepacked(
                    model, text_image, prompts_batch, args.batch_size
                )
                text_loss = segmentation_loss(text_logits, target)
            (args.text_loss_weight * text_loss / args.gradient_accumulation).backward()
            text_probability = text_logits.detach().sigmoid()
            del text_logits

            with context:
                wrong_logits = forward_prepacked(
                    model, wrong_image, prompts_batch, args.batch_size
                )
                wrong_consistency = F.mse_loss(
                    wrong_logits.sigmoid(), text_probability
                )
            (
                args.wrong_consistency_weight
                * wrong_consistency
                / args.gradient_accumulation
            ).backward()
            loss = (
                correct_loss.detach()
                + args.text_loss_weight * text_loss.detach()
                + args.wrong_consistency_weight * wrong_consistency.detach()
            )
            del wrong_logits, text_probability
            losses.append(float(loss.detach().cpu()))
            if (
                batch_id % args.gradient_accumulation == 0
                or batch_id == len(loader)
            ):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if batch_id == 1 or batch_id % 20 == 0:
                row = {
                    "phase": "train",
                    "epoch": epoch,
                    "batch": batch_id,
                    "loss": float(loss.detach().cpu()),
                    "correct_loss": float(correct_loss.detach().cpu()),
                    "text_loss": float(text_loss.detach().cpu()),
                    "wrong_consistency": float(wrong_consistency.detach().cpu()),
                    "mean_loss_recent": float(np.mean(losses[-20:])),
                    "lr": optimizer.param_groups[0]["lr"],
                    "elapsed_sec": round(time.time() - started, 2),
                    "query_file": batch["query_file"][0],
                    "correct_file": batch["correct_file"][0],
                    "wrong_file": batch["wrong_file"][0],
                }
                if device.type == "cuda":
                    row["cuda_peak_mib"] = round(
                        torch.cuda.max_memory_allocated(device) / 1024**2, 1
                    )
                print(json.dumps(row), flush=True)
                with metrics_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")

        if not validation_samples:
            validation_samples = build_validation_samples(
                model,
                index,
                prompts,
                profile["val_pattern"],
                profile["class_id"],
                profile["wrong_class_id"],
                args.image_size,
                args.reference_mode,
                args.reference_alpha,
                args.max_val_cases,
                device,
            )
        rows = evaluate(
            model, validation_samples, device, args.threshold, args.eval_batch_size
        )
        summary = {
            "phase": "epoch",
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            **summarize(rows),
        }
        print(json.dumps(summary), flush=True)
        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(summary) + "\n")
        with (output_dir / f"val_epoch_{epoch:02d}.jsonl").open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
        checkpoint = {
            "epoch": epoch,
            "trainable_state_dict": trainable_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "summary": summary,
            "config": config,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        torch.save(checkpoint, output_dir / f"epoch_{epoch:02d}.pt")
        if summary["dice_gain"] > best_gain:
            best_gain = summary["dice_gain"]
            torch.save(checkpoint, output_dir / "best_reference_gain.pt")


if __name__ == "__main__":
    main()
