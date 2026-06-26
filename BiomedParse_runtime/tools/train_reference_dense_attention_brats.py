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
    "brats_t2w_core": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T2w",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T2w",
        "val_pattern": "MR_BraTS-T2w*.npz",
        "class_id": 1,
        "wrong_class_id": 2,
        "train_prompt": "non-enhancing tumor core in head T2 weighted MR",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_brats_t2w_core_20260617",
        "survey_dice": 0.319731,
    },
    "brats_t1n_core": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1n",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T1n",
        "val_pattern": "MR_BraTS-T1n*.npz",
        "class_id": 1,
        "wrong_class_id": 2,
        "train_prompt": "non-enhancing tumor core in head MR naive T1",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_brats_t1n_core_20260617",
        "survey_dice": 0.321620,
    },
    "brats_t2f_core": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T2f",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T2f",
        "val_pattern": "MR_BraTS-T2f*.npz",
        "class_id": 1,
        "wrong_class_id": 2,
        "train_prompt": "non-enhancing tumor core in head MR T2 FLAIR",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_brats_t2f_core_20260617",
        "survey_dice": 0.354890,
    },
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
    "brats_t1n_enhancing": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_BraTS-T1n",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/MRI__MR_BraTS-T1n",
        "val_pattern": "MR_BraTS-T1n*.npz",
        "class_id": 3,
        "wrong_class_id": 2,
        "train_prompt": "enhancing tissue in head MR naive T1",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_brats_t1n_enhancing_20260617",
        "survey_dice": 0.533330,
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
    "pet_autopet_lesion": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz/PET/autoPET",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/PET__autoPET",
        "val_pattern": "PET_autoPET*.npz",
        "class_id": 1,
        "wrong_class_id": 0,
        "train_prompt": "lesion in whole body PET imaging",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_pet_autopet_lesion",
        "survey_dice": 0.304352,
        "foreground_target": True,
    },
    "mr_isles_dwi_stroke": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz/MRI/MR_ISLES_DWI",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/MRI__MR_ISLES_DWI",
        "val_pattern": "MR_ISLES2022_DWI*.npz",
        "class_id": 1,
        "wrong_class_id": 0,
        "train_prompt": "stroke lesion in brain diffusion-weighted MR",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_mr_isles_dwi_stroke",
        "survey_dice": 0.326446,
        "foreground_target": True,
    },
    "ct_lung_lesion": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz/CT/CT_LungLesion",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/CT__CT_LungLesion",
        "val_pattern": "CT_LungLesions*.npz",
        "class_id": 1,
        "wrong_class_id": 0,
        "train_prompt": "lung lesion in chest CT imaging",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_ct_lung_lesion",
        "survey_dice": 0.391456,
        "foreground_target": True,
    },
    "ct_lymph_node": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz/CT/CT_LymphNode",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/CT__CT_LymphNode",
        "val_pattern": "CT_LNQ*.npz",
        "class_id": 1,
        "wrong_class_id": 0,
        "train_prompt": "lymph node in CT imaging",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_ct_lymph_node",
        "survey_dice": 0.293974,
        "foreground_target": True,
    },
    "mr_wmh_flair": {
        "train_dir": WORKSPACE / "dataset/3D_train_npz/MRI/MR_WMH_FLAIR",
        "index_dir": WORKSPACE / "BiomedParse_runtime/reference_indices_compact/MRI__MR_WMH_FLAIR",
        "val_pattern": "MR_WMH_FLAIR*.npz",
        "class_id": 1,
        "wrong_class_id": 0,
        "train_prompt": "white matter hyperintensities in brain FLAIR MRI",
        "output_dir": WORKSPACE / "BiomedParse_runtime/train_outputs/reference_dense_attention_mr_wmh_flair",
        "survey_dice": 0.254191,
        "foreground_target": True,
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


def target_mask(labels: np.ndarray, class_id: int, foreground_target: bool) -> np.ndarray:
    return labels > 0 if foreground_target else labels == class_id


def positive_slices(
    labels: np.ndarray,
    class_id: int,
    foreground_target: bool = False,
) -> np.ndarray:
    return np.flatnonzero(
        target_mask(labels, class_id, foreground_target)
        .reshape(labels.shape[0], -1)
        .any(axis=1)
    )


def search_reference(
    index: SliceVectorIndex,
    query_vector: np.ndarray,
    class_id: int,
    top_k: int,
    foreground_target: bool,
    exclude_file: str | Path | None = None,
) -> list[dict]:
    if not foreground_target:
        return index.search(
            query_vector,
            class_id=class_id,
            exclude_file=exclude_file,
            top_k=top_k,
        )
    candidate = index.label_words.any(axis=1)
    candidate &= index._candidate_mask(exclude_file, None)
    candidate_ids = np.flatnonzero(candidate)
    if len(candidate_ids) == 0:
        return []
    query = np.asarray(query_vector, dtype=np.float32)
    query /= max(float(np.linalg.norm(query)), 1e-12)
    scores = np.asarray(index.vectors[candidate_ids], dtype=np.float32) @ query
    keep = min(int(top_k), len(candidate_ids))
    local_ids = np.argpartition(scores, -keep)[-keep:]
    local_ids = local_ids[np.argsort(scores[local_ids])[::-1]]
    rows = []
    for local_id in local_ids:
        row_id = int(candidate_ids[int(local_id)])
        file_id = int(index.file_ids[row_id])
        rows.append(
            {
                "score": float(scores[int(local_id)]),
                "file": index.files[file_id],
                "slice_id": int(index.slice_ids[row_id]),
                "row_id": row_id,
            }
        )
    return rows


def load_reference(
    result: dict,
    class_id: int,
    image_size: int,
    foreground_target: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(result["file"]) as data:
        image = data["imgs"]
        labels = data["gts"]
    center = int(result["slice_id"])
    reference_image = square_resize(
        pack_25d(image, center).astype(np.float32), image_size, False
    ).clamp(0, 255)
    reference_mask = square_resize(
        target_mask(labels[center], class_id, foreground_target).astype(np.float32),
        image_size,
        True,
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
        wrong_class_id: int,
        foreground_target: bool = False,
    ):
        root = root.resolve()
        indexed_files = [
            Path(path)
            for path in index.files
            if Path(path).parent.resolve() == root
        ]
        self.files = sorted(indexed_files)
        if not self.files:
            indexed_names = {Path(path).name for path in index.files}
            self.files = sorted(
                path for path in root.glob("*.npz") if path.name in indexed_names
            )
        if not self.files:
            raise RuntimeError(
                f"No indexed npz files under {root}; rebuild the index or use a matching train root"
            )
        self.index = index
        self.image_size = image_size
        self.length = length
        self.top_k = top_k
        self.seed = seed
        self.class_id = int(class_id)
        self.wrong_class_id = int(wrong_class_id)
        self.foreground_target = bool(foreground_target)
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
            positives = positive_slices(
                query_labels,
                self.class_id,
                self.foreground_target,
            )
            if len(positives):
                break
        else:
            raise RuntimeError("Could not sample a positive BraTS class-1 slice")

        center = int(rng.choice(positives.tolist()))
        query_vector = self.index.vector_for(query_path, center)
        candidates = search_reference(
            self.index,
            query_vector,
            class_id=self.class_id,
            top_k=self.top_k,
            foreground_target=self.foreground_target,
            exclude_file=query_path,
        )
        if not candidates:
            return self[(item + 1) % self.length]
        selected = rng.choice(candidates)
        reference_image, reference_mask = load_reference(
            selected,
            self.class_id,
            self.image_size,
            self.foreground_target,
        )
        wrong_candidates = (
            self.index.search(
                query_vector,
                class_id=self.wrong_class_id,
                exclude_file=query_path,
                top_k=self.top_k,
            )
            if self.wrong_class_id > 0
            else []
        )
        wrong_selected = rng.choice(wrong_candidates) if wrong_candidates else selected
        wrong_reference_image, wrong_reference_mask = load_reference(
            wrong_selected,
            self.wrong_class_id if wrong_candidates else self.class_id,
            self.image_size,
            False if wrong_candidates else self.foreground_target,
        )
        query_image = square_resize(
            pack_25d(query_image, center).astype(np.float32),
            self.image_size,
            False,
        ).clamp(0, 255)
        target = square_resize(
            target_mask(
                query_labels[center],
                self.class_id,
                self.foreground_target,
            ).astype(np.float32),
            self.image_size,
            True,
        )
        return {
            "image": query_image.to(torch.uint8),
            "target": (target > 0).to(torch.float32),
            "reference_image": reference_image,
            "reference_mask": reference_mask.to(torch.float32),
            "wrong_reference_image": wrong_reference_image,
            "wrong_reference_mask": wrong_reference_mask.to(torch.float32),
            "query_file": query_path.name,
            "query_slice": center,
            "reference_file": Path(selected["file"]).name,
            "reference_slice": int(selected["slice_id"]),
            "reference_score": float(selected["score"]),
            "wrong_reference_file": Path(wrong_selected["file"]).name,
            "wrong_reference_slice": int(wrong_selected["slice_id"]),
            "wrong_reference_score": float(wrong_selected["score"]),
        }


def collate_batch(batch):
    output = {}
    for key in batch[0]:
        values = [item[key] for item in batch]
        if torch.is_tensor(values[0]):
            output[key] = torch.stack(values)
        else:
            output[key] = values
    return output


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
    output = model(inputs, mode="train", slice_batch_size=image.shape[0])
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


def metrics_from_logits(logits: torch.Tensor, target: torch.Tensor, threshold: float):
    if logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(
            logits, target.shape[-2:], mode="bilinear", align_corners=False
        )
    prediction = logits.sigmoid() > threshold
    target = target.bool()
    intersection = (prediction & target).flatten(1).sum(dim=1).float()
    pred_sum = prediction.flatten(1).sum(dim=1).float()
    target_sum = target.flatten(1).sum(dim=1).float()
    dice = (2.0 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)
    precision = (intersection + 1e-6) / (pred_sum + 1e-6)
    recall = (intersection + 1e-6) / (target_sum + 1e-6)
    f1 = (2.0 * precision * recall + 1e-6) / (precision + recall + 1e-6)
    return {
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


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
    foreground_target: bool = False,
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
        positives = positive_slices(labels, class_id, foreground_target)
        if not len(positives):
            continue
        areas = np.asarray(
            [
                target_mask(labels[z], class_id, foreground_target).sum()
                for z in positives
            ]
        )
        center = int(positives[int(areas.argmax())])
        vector = retrieval_vector(model, image, center, device)
        correct = search_reference(
            index,
            vector,
            class_id=class_id,
            top_k=2,
            foreground_target=foreground_target,
        )
        wrong = (
            index.search(vector, class_id=wrong_class_id, top_k=1)
            if wrong_class_id > 0
            else []
        )
        if not correct:
            continue
        query = square_resize(
            pack_25d(image, center).astype(np.float32), image_size, False
        ).clamp(0, 255)
        target = square_resize(
            target_mask(labels[center], class_id, foreground_target).astype(np.float32),
            image_size,
            True,
        )
        correct_row = correct[0]
        if wrong:
            wrong_row = wrong[0]
            wrong_mask_class_id = wrong_class_id
        else:
            wrong_row = correct[1] if len(correct) > 1 else correct[0]
            wrong_mask_class_id = class_id
        correct_image, correct_mask = load_reference(
            correct_row,
            class_id,
            image_size,
            foreground_target,
        )
        wrong_image, wrong_mask = load_reference(
            wrong_row,
            wrong_mask_class_id,
            image_size,
            False if wrong else foreground_target,
        )
        prompt = prompts.get(str(class_id))
        if prompt is None:
            prompt = next(
                value
                for key, value in prompts.items()
                if key != "instance_label"
            )
        samples.append(
            {
                "file": image_path.name,
                "slice": center,
                "prompt": prompt,
                "image": query.to(torch.uint8),
                "target": (target > 0).to(torch.float32),
                "correct_image": correct_image,
                "correct_mask": correct_mask.to(torch.float32),
                "correct_file": Path(correct_row["file"]).name,
                "correct_slice": int(correct_row["slice_id"]),
                "correct_score": float(correct_row["score"]),
                "wrong_image": wrong_image,
                "wrong_mask": wrong_mask.to(torch.float32),
                "wrong_file": Path(wrong_row["file"]).name,
                "wrong_slice": int(wrong_row["slice_id"]),
                "wrong_score": float(wrong_row["score"]),
            }
        )
        if max_cases > 0 and len(samples) >= max_cases:
            break
    return samples


def evaluate(model, samples, device, threshold: float, batch_size: int):
    rows = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            image = torch.stack([sample["image"] for sample in chunk]).to(device)
            target = torch.stack([sample["target"] for sample in chunk]).to(device)
            prompts = [sample["prompt"] for sample in chunk]
            conditions = {
                "text_only": (None, None),
                "correct_reference": (
                    torch.stack([sample["correct_image"] for sample in chunk]).to(device),
                    torch.stack([sample["correct_mask"] for sample in chunk]).to(device),
                ),
                "wrong_reference": (
                    torch.stack([sample["wrong_image"] for sample in chunk]).to(device),
                    torch.stack([sample["wrong_mask"] for sample in chunk]).to(device),
                ),
            }
            for condition, (reference_image, reference_mask) in conditions.items():
                logits = forward_slice(
                    model,
                    image,
                    prompts,
                    reference_image,
                    reference_mask,
                )
                metrics = metrics_from_logits(logits, target, threshold)
                for index, sample in enumerate(chunk):
                    rows.append(
                        {
                            "file": sample["file"],
                            "slice": sample["slice"],
                            "condition": condition,
                            "dice": float(metrics["dice"][index].cpu()),
                            "precision": float(metrics["precision"][index].cpu()),
                            "recall": float(metrics["recall"][index].cpu()),
                            "f1": float(metrics["f1"][index].cpu()),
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
    means = {}
    for condition in conditions:
        condition_rows = [row for row in rows if row["condition"] == condition]
        means[condition] = {
            metric: float(np.mean([row[metric] for row in condition_rows]))
            for metric in ("dice", "precision", "recall", "f1")
        }
    return {
        "by_condition": means,
        "reference_gain": (
            means["correct_reference"]["dice"] - means["text_only"]["dice"]
        ),
        "f1_gain": (
            means["correct_reference"]["f1"] - means["text_only"]["f1"]
        ),
        "correct_wrong_gap": (
            means["correct_reference"]["dice"] - means["wrong_reference"]["dice"]
        ),
        "correct_wrong_f1_gap": (
            means["correct_reference"]["f1"] - means["wrong_reference"]["f1"]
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
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--reference-grid", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--decoder-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--text-loss-weight", type=float, default=0.0)
    parser.add_argument("--wrong-consistency-weight", type=float, default=0.0)
    parser.add_argument("--reference-feature-ratio", type=float, default=-1.0)
    parser.add_argument("--reference-output-init-std", type=float, default=-1.0)
    parser.add_argument(
        "--train-mode",
        choices=("fusion", "adapters", "head"),
        default="fusion",
    )
    parser.add_argument("--adapter-rank", type=int, default=8)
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
        args.steps_per_epoch * args.batch_size,
        args.retrieval_top_k,
        args.seed,
        profile["class_id"],
        profile["wrong_class_id"],
        profile.get("foreground_target", False),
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
        train_decoder_adapters=args.train_mode == "adapters",
        adapter_rank=args.adapter_rank,
        train_full_segmentation_head=args.train_mode == "head",
        reference_output_init_std=(
            args.reference_output_init_std
            if args.reference_output_init_std >= 0
            else 0.01
            if args.train_mode == "head"
            else 0.0
        ),
        reference_feature_ratio=(
            args.reference_feature_ratio
            if args.reference_feature_ratio >= 0
            else 0.25
            if args.train_mode == "head"
            else 0.0
        ),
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
        profile.get("foreground_target", False),
    )
    print(json.dumps({"validation_samples": len(samples)}), flush=True)
    baseline_rows = evaluate(model, samples, device, args.threshold, args.eval_batch_size)
    baseline_summary = summarize(baseline_rows)
    print(
        json.dumps({"phase": "baseline", **baseline_summary}),
        flush=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
    )
    named_trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    fusion_params = [
        p for name, p in named_trainable if name.startswith("reference_dense_fusion.")
    ]
    other_params = [
        p for name, p in named_trainable if not name.startswith("reference_dense_fusion.")
    ]
    optimizer_groups = []
    if fusion_params:
        optimizer_groups.append({"params": fusion_params, "lr": args.lr})
    if other_params:
        optimizer_groups.append({"params": other_params, "lr": args.decoder_lr})
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        weight_decay=args.weight_decay,
    )
    total_steps = max(
        math.ceil(args.epochs * len(loader) / args.gradient_accumulation),
        1,
    )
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
        if args.train_mode == "head":
            model.sem_seg_head.pixel_decoder.train()
            model.sem_seg_head.predictor.train()
            model.sem_seg_head.predictor.language_encoder.eval()
        losses = []
        started = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            image = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            reference_image = batch["reference_image"].to(device, non_blocking=True)
            reference_mask = batch["reference_mask"].to(device, non_blocking=True)
            wrong_reference_image = batch["wrong_reference_image"].to(device, non_blocking=True)
            wrong_reference_mask = batch["wrong_reference_mask"].to(device, non_blocking=True)
            context = (
                torch.autocast(device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else torch.autocast(device.type, enabled=False)
            )
            with context:
                logits = forward_slice(
                    model,
                    image,
                    [profile["train_prompt"]] * image.shape[0],
                    reference_image,
                    reference_mask,
                )
                correct_loss = segmentation_loss(logits, target)
                loss = correct_loss
                text_loss = torch.zeros((), device=device)
                wrong_consistency = torch.zeros((), device=device)
                text_probability = None
                if args.text_loss_weight > 0 or args.wrong_consistency_weight > 0:
                    text_logits = forward_slice(
                        model,
                        image,
                        [profile["train_prompt"]] * image.shape[0],
                        None,
                        None,
                    )
                    if args.text_loss_weight > 0:
                        text_loss = segmentation_loss(text_logits, target)
                        loss = loss + args.text_loss_weight * text_loss
                    text_probability = text_logits.detach().sigmoid()
                if args.wrong_consistency_weight > 0:
                    wrong_logits = forward_slice(
                        model,
                        image,
                        [profile["train_prompt"]] * image.shape[0],
                        wrong_reference_image,
                        wrong_reference_mask,
                    )
                    wrong_consistency = F.mse_loss(
                        wrong_logits.sigmoid(),
                        text_probability,
                    )
                    loss = loss + args.wrong_consistency_weight * wrong_consistency
            (loss / args.gradient_accumulation).backward()
            if step % args.gradient_accumulation == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [parameter for _, parameter in named_trainable], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))
            if step == 1 or step % 20 == 0:
                row = {
                    "phase": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": losses[-1],
                    "correct_loss": float(correct_loss.detach().cpu()),
                    "text_loss": float(text_loss.detach().cpu()),
                    "wrong_consistency": float(wrong_consistency.detach().cpu()),
                    "mean_loss": float(np.mean(losses[-20:])),
                    "lr": optimizer.param_groups[0]["lr"],
                    "elapsed_sec": round(time.time() - started, 2),
                    "query_file": batch["query_file"][0],
                    "reference_file": batch["reference_file"][0],
                }
                if device.type == "cuda":
                    row["cuda_peak_mib"] = round(
                        torch.cuda.max_memory_allocated(device) / 1024**2, 1
                    )
                print(json.dumps(row), flush=True)
                with metrics_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")

        rows = evaluate(model, samples, device, args.threshold, args.eval_batch_size)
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
