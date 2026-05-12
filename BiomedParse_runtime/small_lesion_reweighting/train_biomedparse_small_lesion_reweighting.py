from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BIO_ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge/BiomedParse")
WORKSPACE_ROOT = BIO_ROOT.parent
DEFAULT_CKPT = WORKSPACE_ROOT / "BiomedParse_runtime" / "biomedparse_v2.ckpt"
DEFAULT_TRAIN_ROOT = WORKSPACE_ROOT / "dataset" / "3D_train_npz_all"
DEFAULT_VAL_IMG_DIR = WORKSPACE_ROOT / "dataset" / "3D_val_npz"
DEFAULT_VAL_GT_DIR = WORKSPACE_ROOT / "dataset" / "3D_val_gt" / "3D_val_gt_text"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "BiomedParse_runtime" / "train_outputs" / "small_lesion_reweighting"

if str(BIO_ROOT) not in sys.path:
    sys.path.insert(0, str(BIO_ROOT))

import hydra  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402

from eval_cvpr25_direct import evaluate_case  # noqa: E402
from src.losses.biomedparse_loss import (  # noqa: E402
    BaseAnchoredAreaLoss, BaseAnchoredExistenceLoss,
    BiomedParseLoss3DCLSConsistency,
    ExistenceMarginLoss, SliceTransitionEntropyLoss,
    ParetoDetectionRiskLoss, StudentTLoss2D,
)


SUBDOMAIN_MAP = {
    "CT_LiverTumor": "liver",
    "CT_AdrenalTumor": "adrenal",
    "MR_QIN-PROSTATE-Lesion": "prostate",
    "MR_BraTS-T2w": "brain",
    "MR_RESECT": "brain",
}


def infer_subdomain(path_str: str) -> str:
    for key, subdomain in SUBDOMAIN_MAP.items():
        if key in path_str:
            return subdomain
    return "unknown"


PROMPT_RULES = (
    ("CT_LiverTumor", "Liver tumors detected in abdominal CT imaging"),
    ("CT_AdrenalTumor", "Abdominal CT depiction of adrenocortical carcinoma"),
    ("MR_QIN-PROSTATE-Lesion", "Segmentation of prostate lesions on pelvic MRI scans"),
    ("MR_BraTS-T2w", "Visualization of brain tumor on T2-weighted MRI scans"),
    ("MR_RESECT", "Visualization of brain tumor on MRI scans"),
)

VAL_CASES = (
    "CT_AbdTumor_Adrenal_Ki67_Seg_004.npz",
    "CT_AbdTumor_Adrenal_Ki67_Seg_025.npz",
    "CT_AbdTumor_HCC_009.npz",
    "CT_AbdTumor_HCC_064.npz",
    "MR_QIN-PROSTATE-Lesion_PCAMPMRI-00003_0_1_MR.npz",
    "MR_QIN-PROSTATE-Lesion_PCAMPMRI-00010_0_0_MR.npz",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_prompt(path: Path) -> str:
    path_str = str(path)
    for key, prompt in PROMPT_RULES:
        if key in path_str:
            return prompt
    raise ValueError(f"Unsupported tumor dataset for prompt inference: {path}")


def infer_pattern(path: Path) -> str:
    path_str = str(path)
    for key, _prompt in PROMPT_RULES:
        if key in path_str:
            return key
    return "unknown"


def pad_to_square(volume: np.ndarray, size: int, mode: str) -> torch.Tensor:
    depth, height, width = volume.shape
    if height > width:
        pad_left = (height - width) // 2
        pad_right = height - width - pad_left
        pad_width = ((0, 0), (0, 0), (pad_left, pad_right))
    else:
        pad_left = (width - height) // 2
        pad_right = width - height - pad_left
        pad_width = ((0, 0), (pad_left, pad_right), (0, 0))
    volume = np.pad(volume, pad_width, mode="constant", constant_values=0)
    tensor = torch.from_numpy(volume).unsqueeze(0).float()
    interp_mode = "nearest" if mode == "mask" else "bicubic"
    resized = F.interpolate(
        tensor,
        size=(size, size),
        mode=interp_mode,
        align_corners=False if interp_mode != "nearest" else None,
    )
    return resized.squeeze(0)


def preprocess_volume_and_mask(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    image = pad_to_square(image, size=size, mode="image").to(torch.uint8)
    mask = pad_to_square(mask, size=size, mode="mask").to(torch.uint8)
    return image, mask


def sample_depth_window(
    image: torch.Tensor,
    mask: torch.Tensor,
    max_slices: int,
    *,
    sampling_strategy: str,
    boundary_band_slices: int,
    boundary_focus_prob: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _window_from_center(center_idx: int) -> tuple[int, int]:
        start = max(0, center_idx - max_slices // 2)
        end = start + max_slices
        if end > image.shape[0]:
            end = image.shape[0]
            start = end - max_slices
        return start, end

    def _best_sparse_window(edge_idx: int) -> tuple[int, int]:
        positive_flags = (mask.reshape(mask.shape[0], -1).sum(dim=1) > 0).to(torch.int64)
        prefix = torch.cat([torch.zeros(1, dtype=torch.int64), positive_flags.cumsum(dim=0)], dim=0)
        min_start = max(0, edge_idx - max_slices + 1)
        max_start = min(edge_idx, image.shape[0] - max_slices)
        best_start = None
        best_positive = None
        for start in range(min_start, max_start + 1):
            end = start + max_slices
            positive_count = int((prefix[end] - prefix[start]).item())
            if positive_count <= 0:
                continue
            if best_positive is None or positive_count < best_positive:
                best_positive = positive_count
                best_start = start
        if best_start is None:
            return _window_from_center(edge_idx)
        return best_start, best_start + max_slices

    def _best_context_window(edge_idx: int) -> tuple[int, int]:
        positive_flags = (mask.reshape(mask.shape[0], -1).sum(dim=1) > 0).to(torch.int64)
        prefix = torch.cat([torch.zeros(1, dtype=torch.int64), positive_flags.cumsum(dim=0)], dim=0)
        min_start = max(0, edge_idx - max_slices + 1)
        max_start = min(edge_idx, image.shape[0] - max_slices)
        best_start = None
        best_score = None
        best_positive = None
        for start in range(min_start, max_start + 1):
            end = start + max_slices
            positive_count = int((prefix[end] - prefix[start]).item())
            negative_count = max_slices - positive_count
            if positive_count <= 0 or negative_count <= 0:
                continue
            # Prefer windows that include both positive and negative context,
            # while keeping the positive fraction close to half-and-half.
            balance_penalty = abs(positive_count - negative_count)
            score = (balance_penalty, -negative_count, positive_count)
            if best_score is None or score < best_score:
                best_score = score
                best_start = start
                best_positive = positive_count
        if best_start is None:
            return _best_sparse_window(edge_idx)
        return best_start, best_start + max_slices

    if max_slices <= 0 or image.shape[0] <= max_slices:
        return image, mask, 0, image.shape[0]

    positive_slices = torch.nonzero(mask.reshape(mask.shape[0], -1).sum(dim=1) > 0, as_tuple=False).flatten()
    if len(positive_slices) > 0:
        positive_list = [int(v) for v in positive_slices.tolist()]
        band = max(1, boundary_band_slices)
        leading = positive_list[:band]
        trailing = positive_list[-band:]
        boundary_candidates = sorted(set(leading + trailing))

        if sampling_strategy == "center_positive":
            center_idx = int(random.choice(positive_list))
            start, end = _window_from_center(center_idx)
        elif sampling_strategy == "boundary_positive":
            center_idx = int(random.choice(boundary_candidates))
            start, end = _window_from_center(center_idx)
        elif sampling_strategy == "mixed_positive":
            if random.random() < boundary_focus_prob:
                center_idx = int(random.choice(boundary_candidates))
            else:
                center_idx = int(random.choice(positive_list))
            start, end = _window_from_center(center_idx)
        elif sampling_strategy == "boundary_sparse":
            edge_idx = int(random.choice(boundary_candidates))
            start, end = _best_sparse_window(edge_idx)
        elif sampling_strategy == "boundary_context":
            edge_idx = int(random.choice(boundary_candidates))
            start, end = _best_context_window(edge_idx)
        elif sampling_strategy == "consecutive_center":
            # Take max_slices consecutive slices centered on a random positive slice.
            # This gives the model z-axis context from adjacent slices.
            center_idx = int(random.choice(positive_list))
            start = max(0, center_idx - max_slices // 2)
            end = min(image.shape[0], start + max_slices)
            if end - start < max_slices:
                start = max(0, end - max_slices)
        else:
            raise ValueError(f"Unsupported sampling strategy: {sampling_strategy}")
    else:
        center_idx = image.shape[0] // 2
        start, end = _window_from_center(center_idx)
    return image[start:end], mask[start:end], start, end


class TumorVolumeDataset(Dataset):
    def __init__(
        self,
        root: Path,
        size: int,
        max_slices: int,
        max_samples: int,
        include_patterns: tuple[str, ...],
        balanced_sampling: bool,
        sampling_strategy: str,
        boundary_band_slices: int,
        boundary_focus_prob: float,
        seed: int,
    ):
        self.size = size
        self.max_slices = max_slices
        self.sampling_strategy = sampling_strategy
        self.boundary_band_slices = boundary_band_slices
        self.boundary_focus_prob = boundary_focus_prob
        self.files: list[Path] = []
        rng = random.Random(seed)

        all_paths = sorted(root.rglob("*.npz"))
        pattern_to_files: dict[str, list[Path]] = {}
        for pattern in include_patterns:
            pattern_to_files[pattern] = [path for path in all_paths if pattern in str(path)]

        if balanced_sampling and max_samples > 0 and include_patterns:
            per_pattern = max(1, max_samples // len(include_patterns))
            selected: list[Path] = []
            for pattern in include_patterns:
                files = list(pattern_to_files[pattern])
                rng.shuffle(files)
                selected.extend(files[:per_pattern])
            remaining_budget = max_samples - len(selected)
            if remaining_budget > 0:
                leftovers: list[Path] = []
                for pattern in include_patterns:
                    leftovers.extend(pattern_to_files[pattern][per_pattern:])
                rng.shuffle(leftovers)
                selected.extend(leftovers[:remaining_budget])
            self.files = selected
        else:
            for pattern in include_patterns:
                self.files.extend(pattern_to_files[pattern])
            self.files = sorted(set(self.files))
            if max_samples > 0:
                self.files = self.files[:max_samples]

        rng.shuffle(self.files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict:
        path = self.files[index]
        data = np.load(path, allow_pickle=True)
        image, mask = preprocess_volume_and_mask(data["imgs"], data["gts"], size=self.size)
        image, mask, slice_start, slice_end = sample_depth_window(
            image,
            mask,
            max_slices=self.max_slices,
            sampling_strategy=self.sampling_strategy,
            boundary_band_slices=self.boundary_band_slices,
            boundary_focus_prob=self.boundary_focus_prob,
        )
        return {
            "image": image,
            "labels": (mask > 0).to(torch.uint8),
            "text": infer_prompt(path),
            "path": str(path),
            "slice_start": slice_start,
            "slice_end": slice_end,
        }


def collate_single_volume(batch: list[dict]) -> dict:
    if len(batch) != 1:
        raise ValueError("This training setup expects batch size 1 for 3D volumes.")
    sample = batch[0]
    return {
        "image": sample["image"].unsqueeze(0),
        "labels": sample["labels"].unsqueeze(0).unsqueeze(1),
        "text": [sample["text"]],
        "path": sample["path"],
        "slice_start": sample["slice_start"],
        "slice_end": sample["slice_end"],
    }


def compute_slice_weights(
    labels: torch.Tensor,
    *,
    positive_slice_weight: float,
    small_lesion_alpha: float,
    max_small_lesion_weight: float,
) -> torch.Tensor:
    if labels.ndim != 5:
        raise ValueError(f"Expected labels shape [B, P, D, H, W], got {tuple(labels.shape)}")

    binary = (labels > 0).float()
    slice_area = binary.sum(dim=(-1, -2))
    positive_mask = slice_area > 0
    weights = torch.ones_like(slice_area, dtype=torch.float32)

    if positive_slice_weight != 1.0:
        weights = torch.where(positive_mask, weights * positive_slice_weight, weights)

    if small_lesion_alpha > 0:
        positive_count = positive_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        mean_positive_area = (slice_area * positive_mask).sum(dim=-1, keepdim=True) / positive_count
        relative_smallness = (mean_positive_area / slice_area.clamp_min(1.0)).pow(small_lesion_alpha)
        relative_smallness = relative_smallness.clamp(1.0, max_small_lesion_weight)
        weights = torch.where(positive_mask, weights * relative_smallness, weights)

    weights = weights / weights.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    return weights


def load_model(checkpoint: Path, config_name: str, device: torch.device):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(BIO_ROOT / "configs" / "model"), job_name="small_lesion_reweighting_train", version_base=None):
        cfg = compose(config_name=config_name)
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    return model.to(device)


def maybe_resume_model(model, resume_model: Path | None) -> None:
    if resume_model is None:
        return
    payload = torch.load(resume_model, map_location="cpu", weights_only=False)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state_dict, strict=False)


def set_trainable_modules(
    model,
    *,
    freeze_backbone: bool,
    freeze_language_encoder: bool,
    freeze_pixel_decoder: bool,
    trainable_scope: str,
    unfreeze_backbone_last: int = 0,
) -> None:
    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False
        if unfreeze_backbone_last > 0:
            for layer in model.backbone.layers[-unfreeze_backbone_last:]:
                for param in layer.parameters():
                    param.requires_grad = True
    if freeze_language_encoder and hasattr(model.sem_seg_head.predictor, "language_encoder"):
        for param in model.sem_seg_head.predictor.language_encoder.parameters():
            param.requires_grad = False
    if freeze_pixel_decoder:
        for param in model.sem_seg_head.pixel_decoder.parameters():
            param.requires_grad = False

    if trainable_scope == "full_head":
        return
    if trainable_scope == "predictor_only":
        for param in model.sem_seg_head.pixel_decoder.parameters():
            param.requires_grad = False
        return
    if trainable_scope == "adapter_only":
        for param in model.parameters():
            param.requires_grad = False
        predictor = model.sem_seg_head.predictor
        trainable_prefixes = [
            "decoder_adapters",
            "classifier_adapters",
            "query_feat_",
            "query_embed_",
            "classifier_query",
            "mask_embed",
            "classifier",
            "decoder_norm",
            "class_embed",
        ]
        for name, param in predictor.named_parameters():
            if any(name.startswith(prefix) for prefix in trainable_prefixes):
                param.requires_grad = True
        return
    raise ValueError(f"Unsupported trainable scope: {trainable_scope}")


def maybe_enable_decoder_adapters(model, *, peft_mode: str, adapter_rank: int, adapter_scale: float) -> None:
    predictor = model.sem_seg_head.predictor
    if peft_mode == "none":
        return
    if peft_mode == "decoder_adapter":
        if not hasattr(predictor, "enable_adapters"):
            raise AttributeError("Predictor does not support decoder adapters.")
        predictor.enable_adapters(rank=adapter_rank, scale=adapter_scale, include_classifier=True)
        device = next(model.parameters()).device
        predictor.to(device)
        return
    raise ValueError(f"Unsupported PEFT mode: {peft_mode}")


def count_trainable_params(model) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": int(trainable), "total": int(total)}


@dataclass
class EvalResult:
    mean_f1: float
    mean_dsc_tp: float
    rows: list[dict]


@torch.no_grad()
def precompute_base_statistics(
    model,
    files: list[Path],
    size: int,
    device: torch.device,
    slice_batch_size: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Run the base model on every training volume and cache per-slice statistics.

    Returns (exist_cache, area_cache) where:
      exist_cache: str(file_path) -> tensor [P, D]  existence logits
      area_cache:  str(file_path) -> tensor [P, D]  sigmoid mask area per slice
    """
    exist_cache: dict[str, torch.Tensor] = {}
    area_cache: dict[str, torch.Tensor] = {}
    model.eval()
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    for idx, path in enumerate(files):
        data = np.load(path, allow_pickle=True)
        image, _mask = preprocess_volume_and_mask(data["imgs"], data["gts"], size=size)
        image = image.unsqueeze(0).to(device)
        prompt = infer_prompt(path)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            output = model({"image": image, "text": [prompt]}, mode="train", slice_batch_size=slice_batch_size)
        preds = output["predictions"]
        exist_cache[str(path)] = preds["object_existence"].squeeze(0).cpu()  # [P, D]
        # Compute sigmoid mask area per slice: [P, D, H, W] -> [P, D]
        area_cache[str(path)] = preds["pred_gmasks"].sigmoid().squeeze(0).mean(dim=(-1, -2)).cpu()  # [P, D]
        if (idx + 1) % 10 == 0:
            print(f"  Precomputed base stats: {idx + 1}/{len(files)}", flush=True)
    return exist_cache, area_cache


def evaluate_selected_cases(model, device: torch.device, slice_batch_size: int, max_cases: int = 0) -> EvalResult:
    rows = []
    filenames = list(VAL_CASES)
    if max_cases > 0:
        filenames = filenames[:max_cases]
    for filename in filenames:
        metric, _ = evaluate_case(
            model=model.eval(),
            img_path=str(DEFAULT_VAL_IMG_DIR / filename),
            gt_path=str(DEFAULT_VAL_GT_DIR / filename),
            device=device,
            slice_batch_size=slice_batch_size,
        )
        rows.append({"file": filename, **metric})
    mean_f1 = float(np.mean([r["F1"] for r in rows]))
    mean_dsc_tp = float(np.mean([r["DSC_TP"] for r in rows]))
    return EvalResult(mean_f1=mean_f1, mean_dsc_tp=mean_dsc_tp, rows=rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tumor-aware BiomedParse fine-tuning with small-lesion slice reweighting")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--resume-model", type=Path, default=None)
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config-name", default="biomedparse_3D")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--slice-batch-size", type=int, default=4)
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--max-slices-per-volume", type=int, default=8)
    parser.add_argument("--max-train-samples", type=int, default=50)
    parser.add_argument("--balanced-sampling", action="store_true")
    parser.add_argument(
        "--sampling-strategy",
        choices=["center_positive", "boundary_positive", "mixed_positive", "boundary_sparse", "boundary_context", "consecutive_center"],
        default="center_positive",
    )
    parser.add_argument("--boundary-band-slices", type=int, default=1)
    parser.add_argument("--boundary-focus-prob", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--positive-slice-weight", type=float, default=1.0)
    parser.add_argument("--small-lesion-alpha", type=float, default=0.0)
    parser.add_argument("--max-small-lesion-weight", type=float, default=4.0)
    parser.add_argument("--seg-loss", choices=["bce", "bce_tloss"], default="bce")
    parser.add_argument("--tloss-weight", type=float, default=0.0)
    parser.add_argument("--tloss-nu", type=float, default=1.0)
    parser.add_argument("--tloss-positive-only", action="store_true")
    parser.add_argument("--pareto-coeff", type=float, default=0.0)
    parser.add_argument("--pareto-tau", type=float, default=0.1)
    parser.add_argument("--base-anchor-coeff", type=float, default=0.0)
    parser.add_argument("--base-anchor-k", type=float, default=2.0)
    parser.add_argument("--base-anchor-c", type=float, default=1.0)
    parser.add_argument("--base-anchor-area-coeff", type=float, default=0.0)
    parser.add_argument("--subdomain-rho", type=float, default=0.0)
    parser.add_argument("--subdomain-tau", type=float, default=1.0)
    parser.add_argument("--subdomain-ema", type=float, default=0.9)
    parser.add_argument("--existence-margin-coeff", type=float, default=0.0)
    parser.add_argument("--existence-margin", type=float, default=1.0)
    parser.add_argument("--entropy-transition-coeff", type=float, default=0.0)
    parser.add_argument("--online-dice-ema", type=float, default=0.0)
    parser.add_argument("--online-dice-coeff", type=float, default=0.0)
    parser.add_argument("--gradient-balance-temp", type=float, default=0.0)
    parser.add_argument("--consistency-coeff", type=float, default=0.0)
    parser.add_argument("--freeze-pixel-decoder", action="store_true")
    parser.add_argument("--trainable-scope", choices=["full_head", "predictor_only", "adapter_only"], default="full_head")
    parser.add_argument("--peft-mode", choices=["none", "decoder_adapter"], default="none")
    parser.add_argument("--adapter-rank", type=int, default=16)
    parser.add_argument("--adapter-scale", type=float, default=0.1)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--unfreeze-backbone-last", type=int, default=0)
    parser.add_argument("--freeze-language-encoder", action="store_true")
    parser.add_argument("--eval-before-train", action="store_true")
    parser.add_argument("--max-val-cases", type=int, default=0)
    parser.add_argument(
        "--include-patterns",
        nargs="*",
        default=["CT_LiverTumor", "CT_AdrenalTumor", "MR_QIN-PROSTATE-Lesion", "MR_BraTS-T2w", "MR_RESECT"],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2, default=str)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    dataset = TumorVolumeDataset(
        root=args.train_root,
        size=args.train_size,
        max_slices=args.max_slices_per_volume,
        max_samples=args.max_train_samples,
        include_patterns=tuple(args.include_patterns),
        balanced_sampling=args.balanced_sampling,
        sampling_strategy=args.sampling_strategy,
        boundary_band_slices=args.boundary_band_slices,
        boundary_focus_prob=args.boundary_focus_prob,
        seed=args.seed,
    )
    if len(dataset) == 0:
        raise ValueError("No training samples matched the requested tumor patterns.")
    print(f"Loaded {len(dataset)} tumor training volumes.", flush=True)
    selected_counts: dict[str, int] = {}
    for path in dataset.files:
        key = infer_pattern(path)
        selected_counts[key] = selected_counts.get(key, 0) + 1
    print(json.dumps({"selected_counts": selected_counts}, ensure_ascii=False), flush=True)

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_single_volume,
    )

    model = load_model(args.checkpoint, args.config_name, device)
    maybe_resume_model(model, args.resume_model)
    maybe_enable_decoder_adapters(
        model,
        peft_mode=args.peft_mode,
        adapter_rank=args.adapter_rank,
        adapter_scale=args.adapter_scale,
    )
    set_trainable_modules(
        model,
        freeze_backbone=args.freeze_backbone,
        freeze_language_encoder=args.freeze_language_encoder,
        freeze_pixel_decoder=args.freeze_pixel_decoder,
        trainable_scope=args.trainable_scope,
        unfreeze_backbone_last=args.unfreeze_backbone_last,
    )
    print(json.dumps({"param_counts": count_trainable_params(model)}, ensure_ascii=False), flush=True)
    robust_loss = None
    robust_loss_coeff = 0.0
    if args.seg_loss == "bce_tloss":
        robust_loss = StudentTLoss2D(nu=args.tloss_nu, reduction="none")
        robust_loss_coeff = args.tloss_weight if args.tloss_weight > 0 else 0.05

    pareto_loss = None
    if args.pareto_coeff > 0:
        pareto_loss = ParetoDetectionRiskLoss(tau=args.pareto_tau, reduction="mean")

    base_anchor_loss = None
    base_anchor_area_loss = None
    base_existence_cache: dict[str, torch.Tensor] = {}
    base_area_cache: dict[str, torch.Tensor] = {}
    need_base_stats = args.base_anchor_coeff > 0 or args.base_anchor_area_coeff > 0
    if need_base_stats:
        if args.base_anchor_coeff > 0:
            base_anchor_loss = BaseAnchoredExistenceLoss(k=args.base_anchor_k, c=args.base_anchor_c, reduction="mean")
        if args.base_anchor_area_coeff > 0:
            base_anchor_area_loss = BaseAnchoredAreaLoss(reduction="mean")
        print("Precomputing base statistics...", flush=True)
        base_existence_cache, base_area_cache = precompute_base_statistics(
            model, dataset.files, size=args.train_size, device=device, slice_batch_size=args.slice_batch_size,
        )
        print(f"  Done: {len(base_existence_cache)} volumes cached.", flush=True)

    exist_margin_loss = None
    if args.existence_margin_coeff > 0:
        exist_margin_loss = ExistenceMarginLoss(margin=args.existence_margin, reduction="mean")

    entropy_loss = None
    if args.entropy_transition_coeff > 0:
        entropy_loss = SliceTransitionEntropyLoss(reduction="mean")

    loss_fn = BiomedParseLoss3DCLSConsistency(
        loss=torch.nn.BCEWithLogitsLoss(reduction="none"),
        cls_coeff=1.0,
        consistency_coeff=args.consistency_coeff,
        robust_loss=robust_loss,
        robust_loss_coeff=robust_loss_coeff,
        robust_positive_only=args.tloss_positive_only,
        pareto_loss=pareto_loss,
        pareto_coeff=args.pareto_coeff,
        base_anchor_loss=base_anchor_loss,
        base_anchor_coeff=args.base_anchor_coeff,
        base_anchor_area_loss=base_anchor_area_loss,
        base_anchor_area_coeff=args.base_anchor_area_coeff,
        existence_margin_loss=exist_margin_loss,
        existence_margin_coeff=args.existence_margin_coeff,
        entropy_transition_loss=entropy_loss,
        entropy_transition_coeff=args.entropy_transition_coeff,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # Online Dice / Gradient-balance state
    online_dice_ema: dict[str, float] = {}
    grad_balance_ema: dict[str, float] = {}

    history: list[dict] = []
    if args.eval_before_train:
        baseline = evaluate_selected_cases(
            model,
            device=device,
            slice_batch_size=args.slice_batch_size,
            max_cases=args.max_val_cases,
        )
        history.append(
            {
                "epoch": 0,
                "train_loss": None,
                "mean_f1": baseline.mean_f1,
                "mean_dsc_tp": baseline.mean_dsc_tp,
                "per_case": baseline.rows,
            }
        )
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)

    best_score = -float("inf")
    subdomain_ema: dict[str, float] = {}
    subdomain_counts: dict[str, int] = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        epoch_subdomain_losses: dict[str, list[float]] = {}
        epoch_start = time.time()
        for step, batch in enumerate(dataloader, start=1):
            image = batch["image"].to(device)
            labels = batch["labels"].to(device)
            slice_weights = compute_slice_weights(
                labels,
                positive_slice_weight=args.positive_slice_weight,
                small_lesion_alpha=args.small_lesion_alpha,
                max_small_lesion_weight=args.max_small_lesion_weight,
            )
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                output = model({"image": image, "text": batch["text"]}, mode="train", slice_batch_size=args.slice_batch_size)
                base_exist = None
                base_area = None
                if base_existence_cache and batch["path"] in base_existence_cache:
                    full_exist = base_existence_cache[batch["path"]]
                    base_exist = full_exist[:, batch["slice_start"]:batch["slice_end"]].unsqueeze(0)  # [1, P, D]
                if base_area_cache and batch["path"] in base_area_cache:
                    full_area = base_area_cache[batch["path"]]
                    base_area = full_area[:, batch["slice_start"]:batch["slice_end"]].unsqueeze(0)  # [1, P, D]
                loss = loss_fn(
                    output["predictions"], labels, slice_weights=slice_weights,
                    base_existence_logits=base_exist, base_pred_gmasks=base_area,
                )

            if args.subdomain_rho > 0:
                sd = infer_subdomain(batch["path"])
                loss_val = float(loss.item())
                if sd not in subdomain_ema:
                    subdomain_ema[sd] = loss_val
                else:
                    subdomain_ema[sd] = args.subdomain_ema * subdomain_ema[sd] + (1 - args.subdomain_ema) * loss_val
                epoch_subdomain_losses.setdefault(sd, []).append(loss_val)
                subdomain_counts[sd] = subdomain_counts.get(sd, 0) + 1

                # Soft-minimax: p_g = exp(tau * L_g) / sum(exp(tau * L_h))
                ema_values = list(subdomain_ema.values())
                ema_keys = list(subdomain_ema.keys())
                logits = torch.tensor([args.subdomain_tau * v for v in ema_values], device=device)
                weights = torch.softmax(logits, dim=0)
                weight_map = dict(zip(ema_keys, weights.tolist()))
                robust_weight = weight_map.get(sd, 1.0) * len(ema_keys)
                loss = loss * (1.0 - args.subdomain_rho) + loss * robust_weight * args.subdomain_rho

            # D2-math-4: Online Dice-weighted slice importance
            if args.online_dice_ema > 0 and args.online_dice_coeff > 0:
                with torch.no_grad():
                    target_flat_for_dice = target_flat.reshape(batch_size * num_masks, 1, depth, height, width)
                    pred_bin = (pred_flat.sigmoid() > 0.5).float()
                    intersection = (pred_bin * target_flat_for_dice).sum(dim=(-1, -2, -3))
                    union = pred_bin.sum(dim=(-1, -2, -3)) + target_flat_for_dice.sum(dim=(-1, -2, -3))
                    dice = (2 * intersection + 1) / (union + 1)
                    mean_dice = float(dice.mean())
                    if "global" not in online_dice_ema:
                        online_dice_ema["global"] = mean_dice
                    online_dice_ema["global"] = (args.online_dice_ema * online_dice_ema["global"] +
                                                 (1 - args.online_dice_ema) * mean_dice)
                loss = loss * (1.0 + args.online_dice_coeff * (1.0 - online_dice_ema["global"]))

            # D2-math-5: Gradient-balanced slice weighting (uncertainty-based)
            if args.gradient_balance_temp > 0:
                with torch.no_grad():
                    exist_prob = predictions["object_existence"].sigmoid()
                    uncertainty = 1.0 - 2.0 * (exist_prob - 0.5).abs()  # [B, P, D]
                    slice_uncert = uncertainty.mean(dim=(0, 1))  # [D]
                    weights = torch.softmax(args.gradient_balance_temp * slice_uncert, dim=0)
                    loss = loss * (weights.sum() * weights.mean())  # reweight by uncertainty

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_losses.append(float(loss.item()))
            if step == 1 or step % 20 == 0 or step == len(dataloader):
                positive_slices = int((labels.sum(dim=(-1, -2)) > 0).sum().item())
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "step": step,
                            "steps_total": len(dataloader),
                            "loss": round(float(loss.item()), 6),
                            "depth": int(image.shape[1]),
                            "positive_slices": positive_slices,
                            "slice_weight_max": round(float(slice_weights.max().item()), 4),
                            "path": batch["path"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

        eval_result = evaluate_selected_cases(
            model,
            device=device,
            slice_batch_size=args.slice_batch_size,
            max_cases=args.max_val_cases,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "mean_f1": eval_result.mean_f1,
            "mean_dsc_tp": eval_result.mean_dsc_tp,
            "seconds": round(time.time() - epoch_start, 3),
            "per_case": eval_result.rows,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        ckpt_path = args.output_dir / f"epoch_{epoch:02d}.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history}, ckpt_path)
        if row["mean_dsc_tp"] > best_score:
            best_score = row["mean_dsc_tp"]
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history}, args.output_dir / "best.pt")

        with (args.output_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
