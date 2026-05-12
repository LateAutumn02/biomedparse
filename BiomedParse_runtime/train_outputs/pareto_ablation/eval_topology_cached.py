"""Evaluate topology postprocessing using cached model outputs.

1. Run model once per case, cache probability maps to disk.
2. Apply different topology configurations to cached outputs.
3. Compare metrics.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BIO_ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge/BiomedParse")
if str(BIO_ROOT) not in sys.path:
    sys.path.insert(0, str(BIO_ROOT))

from eval_cvpr25_direct import load_model  # noqa: E402
from utils import process_input, process_output  # noqa: E402
from inference import merge_multiclass_masks  # noqa: E402
from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402
from topology_postprocess import topology_refine  # noqa: E402

WORKSPACE = BIO_ROOT.parent
VAL_IMG = WORKSPACE / "dataset" / "3D_val_npz"
VAL_GT = WORKSPACE / "dataset" / "3D_val_gt" / "3D_val_gt_text"
CKPT = WORKSPACE / "BiomedParse_runtime" / "biomedparse_v2.ckpt"
CACHE_DIR = WORKSPACE / "BiomedParse_runtime" / "train_outputs" / "pareto_ablation" / "topo_cache"

# Use 6 cases from training validation + all available HCC/Adrenal/Liver cases
VAL_CASES = (
    "CT_AbdTumor_Adrenal_Ki67_Seg_004.npz",
    "CT_AbdTumor_Adrenal_Ki67_Seg_025.npz",
    "CT_AbdTumor_HCC_009.npz",
    "CT_AbdTumor_HCC_064.npz",
    "MR_QIN-PROSTATE-Lesion_PCAMPMRI-00003_0_1_MR.npz",
    "MR_QIN-PROSTATE-Lesion_PCAMPMRI-00010_0_0_MR.npz",
)


def cache_model_outputs(model, cases, device):
    """Run model on all cases and cache (prob, exist, metadata) to disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for path in cases:
        cache_file = CACHE_DIR / f"{Path(path).stem}.pkl"
        if cache_file.exists():
            continue

        img_path = VAL_IMG / path
        gt_path = VAL_GT / path
        if not img_path.exists() or not gt_path.exists():
            print(f"  SKIP {path}: not found")
            continue

        npz_data = np.load(img_path, allow_pickle=True)
        imgs = npz_data["imgs"]
        text_prompts = npz_data["text_prompts"].item()
        ids = [int(_) for _ in text_prompts.keys() if _ != "instance_label"]
        ids.sort()
        text = "[SEP]".join([text_prompts[str(i)] for i in ids])

        imgs, pad_width, padded_size, valid_axis = process_input(imgs, 512)
        imgs = imgs.to(device).int()

        with torch.no_grad():
            output = model({"image": imgs.unsqueeze(0), "text": [text]},
                           mode="eval", slice_batch_size=2)

        mask_preds = output["predictions"]["pred_gmasks"]  # [1, P, D, H, W]
        mask_preds = F.interpolate(mask_preds, size=(512, 512), mode="bicubic",
                                   align_corners=False, antialias=True)
        prob = mask_preds.sigmoid().squeeze(0).cpu()  # [P, D, 512, 512]
        exist = output["predictions"]["object_existence"].sigmoid().squeeze(0).cpu()  # [P, D]

        data = {
            "prob": prob,
            "exist": exist,
            "ids": ids,
            "pad_width": pad_width,
            "padded_size": padded_size,
            "valid_axis": valid_axis,
            "instance_label": int(text_prompts["instance_label"]),
        }
        with open(cache_file, "wb") as f:
            pickle.dump(data, f)
        print(f"  Cached: {path}")


def eval_from_cache(case_name, topo_kwargs=None, threshold=0.5):
    """Evaluate one case from cached outputs with optional topology refine."""
    cache_file = CACHE_DIR / f"{case_name}.pkl"
    with open(cache_file, "rb") as f:
        data = pickle.load(f)

    prob = data["prob"]  # [P, D, 512, 512] or [D, 512, 512]
    exist = data["exist"]  # [P, D] or [D]
    if prob.ndim == 3:
        prob = prob.unsqueeze(0)  # [D, 512, 512] -> [1, D, 512, 512]
    if exist.ndim == 1:
        exist = exist.unsqueeze(0)  # [D] -> [1, D]
    P = prob.shape[0]
    device = torch.device("cpu")

    refined_masks = []
    for p in range(P):
        prob_p = prob[p]  # [D, 512, 512]
        exist_p = exist[p]  # [D]

        if topo_kwargs is not None:
            prob_np = prob_p.numpy()
            binary = topology_refine(prob_np, threshold=threshold, **topo_kwargs)
            mask_p = torch.from_numpy(binary).float()
        else:
            mask_p = (prob_p > threshold).float()

        exist_mask_3d = (exist_p > threshold).float().unsqueeze(-1).unsqueeze(-1)
        refined_masks.append(mask_p * exist_mask_3d)

    refined = torch.stack(refined_masks, dim=0)  # [P, D, 512, 512]
    mask = merge_multiclass_masks(refined, data["ids"])  # [D, 512, 512]
    mask = process_output(mask, data["pad_width"], data["padded_size"], data["valid_axis"])

    gt_path = VAL_GT / f"{case_name}.npz"
    gt = np.load(gt_path, allow_pickle=True)["gts"]
    metric = evaluate_segmentation(
        gt_npz=gt, seg_npz=mask,
        instance_label=data["instance_label"], class_ids=data["ids"],
    )
    return metric


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Step 1: cache
    print("\n--- Caching model outputs ---")
    model = load_model(str(CKPT), "biomedparse_3D").to(device)
    cache_model_outputs(model, VAL_CASES, device)
    # Free model memory
    del model
    torch.cuda.empty_cache()

    # Step 2: evaluate
    configs = [
        {"name": "baseline", "topo": None},
        {"name": "rm_50vox", "topo": {"min_component_voxels": 50}},
        {"name": "rm_200vox", "topo": {"min_component_voxels": 200}},
        {"name": "rm_50v_2sl", "topo": {"min_component_voxels": 50, "min_component_slices": 2}},
        {"name": "rm+zfill_1", "topo": {"min_component_voxels": 50, "z_fill_max_gap": 1}},
        {"name": "small03", "topo": {"min_component_voxels": 50, "small_lesion_threshold": 0.3}},
        {"name": "combined", "topo": {"min_component_voxels": 50, "min_component_slices": 2, "z_fill_max_gap": 1, "small_lesion_threshold": 0.3}},
    ]

    summary = []
    for cfg in configs:
        print(f"\n{'='*50}")
        print(f"Config: {cfg['name']}")
        rows = []
        for case in VAL_CASES:
            name = Path(case).stem
            cache_file = CACHE_DIR / f"{name}.pkl"
            if not cache_file.exists():
                continue
            metric = eval_from_cache(name, topo_kwargs=cfg["topo"])
            metric["file"] = case
            rows.append(metric)
            print(f"  {case}: F1={metric.get('F1', 'nan')} DSC_TP={metric.get('DSC_TP', 'nan')}")

        valid = [r for r in rows if not np.isnan(r.get("F1", float("nan")))]
        f1 = float(np.mean([r["F1"] for r in valid])) if valid else float("nan")
        dsc_tp = float(np.mean([r["DSC_TP"] for r in valid])) if valid else float("nan")
        print(f"  >>> MEAN F1={f1:.6f} DSC_TP={dsc_tp:.6f} (valid {len(valid)}/{len(rows)})")
        summary.append({"config": cfg["name"], "F1": f1, "DSC_TP": dsc_tp})

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    base = summary[0]
    for r in summary:
        f1_d = r["F1"] - base["F1"] if not np.isnan(r["F1"]) and not np.isnan(base["F1"]) else float("nan")
        dsc_d = r["DSC_TP"] - base["DSC_TP"] if not np.isnan(r["DSC_TP"]) and not np.isnan(base["DSC_TP"]) else float("nan")
        print(f"{r['config']:20s}  F1={r['F1']:.6f} ({f1_d:+.6f})  DSC_TP={r['DSC_TP']:.6f} ({dsc_d:+.6f})")

    print("\nDone.")


if __name__ == "__main__":
    main()
