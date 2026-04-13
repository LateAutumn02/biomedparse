from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BIO_ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge/reproduction/BiomedParse")
WORKSPACE_ROOT = BIO_ROOT.parents[1]
DEFAULT_CKPT = WORKSPACE_ROOT / "BiomedParse_runtime" / "biomedparse_v2.ckpt"
DEFAULT_IMG_DIR = WORKSPACE_ROOT / "dataset" / "3D_val_npz"
DEFAULT_GT_DIR = WORKSPACE_ROOT / "dataset" / "3D_val_gt" / "3D_val_gt_text"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "biomedparse_prompt_sweep_20260413.json"

if str(BIO_ROOT) not in sys.path:
    sys.path.insert(0, str(BIO_ROOT))

import hydra  # noqa: E402
from hydra import compose  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from hydra import initialize_config_dir  # noqa: E402

from inference import merge_multiclass_masks, postprocess  # noqa: E402
from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402
from utils import process_input, process_output  # noqa: E402


CASE_PROMPTS = {
    "CT_AbdTumor_HCC_009.npz": {
        "short_generic": {1: "liver tumor"},
        "clinical_specific": {1: "hepatocellular carcinoma in multiphase abdominal CT"},
    },
    "CT_AbdTumor_HCC_064.npz": {
        "short_generic": {1: "liver tumor"},
        "clinical_specific": {1: "hepatocellular carcinoma in multiphase abdominal CT"},
    },
    "CT_AbdTumor_Adrenal_Ki67_Seg_004.npz": {
        "short_generic": {1: "adrenal tumor"},
        "clinical_specific": {1: "adrenocortical carcinoma in abdominal CT"},
    },
    "CT_AbdTumor_Adrenal_Ki67_Seg_025.npz": {
        "short_generic": {1: "adrenal tumor"},
        "clinical_specific": {1: "adrenocortical carcinoma in abdominal CT"},
    },
    "MR_QIN-PROSTATE-Lesion_PCAMPMRI-00003_0_1_MR.npz": {
        "short_generic": {1: "prostate lesion"},
        "clinical_specific": {1: "clinically significant prostate lesion in pelvic MRI"},
    },
    "MR_QIN-PROSTATE-Lesion_PCAMPMRI-00010_0_0_MR.npz": {
        "short_generic": {1: "prostate lesion"},
        "clinical_specific": {1: "clinically significant prostate lesion in pelvic MRI"},
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prompt sweep for BiomedParse tumor cases")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config-name", default="biomedparse_3D")
    parser.add_argument("--slice-batch-size", type=int, default=4)
    parser.add_argument("--cases", nargs="*", default=sorted(CASE_PROMPTS.keys()))
    return parser.parse_args()


def load_model(checkpoint: Path, config_name: str, device: torch.device):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(BIO_ROOT / "configs" / "model"), job_name="prompt_sweep", version_base=None):
        cfg = compose(config_name=config_name)
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    return model.to(device).eval()


def make_prompt_string(text_prompts: dict[str, str]) -> tuple[list[int], str]:
    ids = sorted(int(k) for k in text_prompts.keys() if k != "instance_label")
    text = "[SEP]".join([text_prompts[str(i)] for i in ids])
    return ids, text


def overridden_prompts(original: dict[str, str], override: dict[int, str] | None) -> dict[str, str]:
    prompts = dict(original)
    if override:
        for key, value in override.items():
            prompts[str(key)] = value
    return prompts


def evaluate_case(model, device: torch.device, img_path: Path, gt_path: Path, prompts: dict[str, str], slice_batch_size: int):
    npz_data = np.load(img_path, allow_pickle=True)
    imgs = npz_data["imgs"]
    ids, text = make_prompt_string(prompts)

    imgs, pad_width, padded_size, valid_axis = process_input(imgs, 512)
    imgs = imgs.to(device).int()

    with torch.no_grad():
        output = model({"image": imgs.unsqueeze(0), "text": [text]}, mode="eval", slice_batch_size=slice_batch_size)

    mask_preds = output["predictions"]["pred_gmasks"]
    mask_preds = F.interpolate(mask_preds, size=(512, 512), mode="bicubic", align_corners=False, antialias=True)
    mask_preds = postprocess(mask_preds, output["predictions"]["object_existence"])
    mask_preds = merge_multiclass_masks(mask_preds, ids)
    mask_preds = process_output(mask_preds, pad_width, padded_size, valid_axis)

    gt = np.load(gt_path, allow_pickle=True)["gts"]
    metrics = evaluate_segmentation(
        gt_npz=gt,
        seg_npz=mask_preds,
        instance_label=int(prompts["instance_label"]),
        class_ids=ids,
    )
    return metrics


def mean_metric(rows: list[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None and not np.isnan(r[key])]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, args.config_name, device)

    results = []
    for case_name in args.cases:
        img_path = args.img_dir / case_name
        gt_path = args.gt_dir / case_name
        data = np.load(img_path, allow_pickle=True)
        original_prompts = data["text_prompts"].item()

        variants = {"original": None}
        variants.update(CASE_PROMPTS.get(case_name, {}))

        for variant_name, override in variants.items():
            prompts = overridden_prompts(original_prompts, override)
            start = time.perf_counter()
            metrics = evaluate_case(
                model=model,
                device=device,
                img_path=img_path,
                gt_path=gt_path,
                prompts=prompts,
                slice_batch_size=args.slice_batch_size,
            )
            elapsed = time.perf_counter() - start
            row = {
                "case": case_name,
                "variant": variant_name,
                "elapsed_seconds": round(elapsed, 3),
                "prompt_map": prompts,
                **metrics,
            }
            results.append(row)
            print(json.dumps({"case": case_name, "variant": variant_name, "DSC": row.get("DSC"), "F1": row.get("F1")}, ensure_ascii=False), flush=True)

    summary = {}
    for variant_name in sorted({r["variant"] for r in results}):
        subset = [r for r in results if r["variant"] == variant_name]
        summary[variant_name] = {
            "n_cases": len(subset),
            "mean_DSC": mean_metric(subset, "DSC"),
            "mean_F1": mean_metric(subset, "F1"),
            "mean_DSC_TP": mean_metric(subset, "DSC_TP"),
        }

    payload = {"summary": summary, "per_case": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
