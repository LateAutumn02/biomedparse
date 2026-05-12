"""Evaluate topology-aware post-processing on validation cases.

Uses the standard evaluate_case for baseline, and a modified version
that applies topology_refine() to raw model probabilities before binarisation.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BIO_ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge/BiomedParse")
if str(BIO_ROOT) not in sys.path:
    sys.path.insert(0, str(BIO_ROOT))

from eval_cvpr25_direct import evaluate_case, load_model  # noqa: E402
from utils import process_input, process_output  # noqa: E402
from inference import merge_multiclass_masks  # noqa: E402
from src.CVPR25_text_eval import evaluate_segmentation  # noqa: E402
from topology_postprocess import topology_refine  # noqa: E402

WORKSPACE = BIO_ROOT.parent
VAL_IMG = WORKSPACE / "dataset" / "3D_val_npz"
VAL_GT = WORKSPACE / "dataset" / "3D_val_gt" / "3D_val_gt_text"
CKPT = WORKSPACE / "BiomedParse_runtime" / "biomedparse_v2.ckpt"


def evaluate_case_topo(model, img_path, gt_path, device, slice_batch_size,
                       threshold=0.5, topo_kwargs=None):
    """evaluate_case variant that applies topology_refine to raw probabilities."""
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
                       mode="eval", slice_batch_size=slice_batch_size)

    mask_preds = output["predictions"]["pred_gmasks"]  # [1, P, D', H', W']
    mask_preds = F.interpolate(mask_preds, size=(512, 512), mode="bicubic",
                               align_corners=False, antialias=True)  # [1, P, D, 512, 512]
    exist = output["predictions"]["object_existence"]  # [1, P, D]

    P = mask_preds.shape[1]
    refined_masks = []
    for p in range(P):
        prob = mask_preds[0, p].sigmoid()  # [D, 512, 512]
        exist_p = exist[0, p].sigmoid()  # [D]

        if topo_kwargs is not None:
            prob_np = prob.cpu().numpy()
            binary = topology_refine(prob_np, threshold=threshold, **topo_kwargs)
            mask_p = torch.from_numpy(binary).to(device).float()
        else:
            mask_p = (prob > threshold).float()

        exist_mask_3d = (exist_p > threshold).float().unsqueeze(-1).unsqueeze(-1)
        refined_masks.append(mask_p * exist_mask_3d)

    refined = torch.stack(refined_masks, dim=0)  # [P, D, 512, 512]
    mask_preds = merge_multiclass_masks(refined, ids)  # [D, 512, 512] class map
    mask_preds = process_output(mask_preds, pad_width, padded_size, valid_axis)

    gt = np.load(gt_path, allow_pickle=True)["gts"]
    metric = evaluate_segmentation(
        gt_npz=gt, seg_npz=mask_preds,
        instance_label=int(text_prompts["instance_label"]), class_ids=ids,
    )
    return metric


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(str(CKPT), "biomedparse_3D").to(device)
    # Use all available cases from the 5 training tumor patterns (not just the 6 val cases)
    # Filter to cases with instance_label != 0 (single-instance) and >= 3 slices
    train_patterns = ("CT_LiverTumor", "CT_AdrenalTumor", "MR_QIN-PROSTATE-Lesion", "MR_RESECT")
    all_cases = sorted(VAL_IMG.glob("*.npz"))
    cases = []
    for c in all_cases:
        if any(p in c.name for p in train_patterns):
            data = np.load(c, allow_pickle=True)
            tp = data["text_prompts"].item()
            if int(tp.get("instance_label", 0)) > 0 and data["imgs"].shape[0] >= 3:
                cases.append(c)
    print(f"Cases: {len(cases)} (tumor, instance_label>0, >=3 slices)")
    if len(cases) > 30:
        np.random.seed(42)
        cases = list(np.random.choice(cases, size=30, replace=False))
        print(f"  Sampled {len(cases)} cases")

    configs = [
        {"name": "baseline", "topo": None},
        {"name": "rm_50vox", "topo": {"min_component_voxels": 50}},
        {"name": "rm_200vox", "topo": {"min_component_voxels": 200}},
        {"name": "rm_50v_2sl", "topo": {"min_component_voxels": 50, "min_component_slices": 2}},
        {"name": "rm+zfill_1", "topo": {"min_component_voxels": 50, "z_fill_max_gap": 1}},
        {"name": "rm+zfill_2", "topo": {"min_component_voxels": 50, "z_fill_max_gap": 2}},
        {"name": "small03", "topo": {"min_component_voxels": 50, "small_lesion_threshold": 0.3}},
        {"name": "combined", "topo": {"min_component_voxels": 50, "min_component_slices": 2, "z_fill_max_gap": 1, "small_lesion_threshold": 0.3}},
    ]

    summary = []
    for cfg in configs:
        print(f"\n{'='*50}")
        print(f"Config: {cfg['name']}  topo={cfg['topo']}")
        rows = []
        for path in cases:
            gt_path = VAL_GT / path.name
            try:
                if cfg["topo"] is None:
                    metric, _ = evaluate_case(model, str(path), str(gt_path), device,
                                              slice_batch_size=2, threshold=0.5)
                else:
                    metric = evaluate_case_topo(model, str(path), str(gt_path), device,
                                                slice_batch_size=2, threshold=0.5,
                                                topo_kwargs=cfg["topo"])
            except torch.cuda.OutOfMemoryError:
                print(f"  {path.name}: OOM, skipping")
                torch.cuda.empty_cache()
                metric = {"F1": float("nan"), "DSC_TP": float("nan"), "DSC": float("nan")}
            torch.cuda.empty_cache()
            metric["file"] = path.name
            rows.append(metric)
            print(f"  {path.name}: F1={metric.get('F1', float('nan'))} DSC_TP={metric.get('DSC_TP', float('nan'))}")

        valid = [r for r in rows if not np.isnan(r.get("F1", float("nan")))]
        f1 = float(np.mean([r["F1"] for r in valid])) if valid else float("nan")
        dsc_tp = float(np.mean([r["DSC_TP"] for r in valid])) if valid else float("nan")
        dsc_vals = [r["DSC"] for r in rows if not np.isnan(r.get("DSC", float("nan")))]
        dsc = float(np.mean(dsc_vals)) if dsc_vals else float("nan")
        print(f"  >>> MEAN F1={f1:.6f}  DSC_TP={dsc_tp:.6f}  DSC={dsc:.6f}  (valid {len(valid)}/{len(rows)})")
        summary.append({"config": cfg["name"], "F1": f1, "DSC_TP": dsc_tp, "DSC": dsc})

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    base = summary[0]
    for r in summary:
        f1_d = r["F1"] - base["F1"] if not np.isnan(r["F1"]) else float("nan")
        dsc_d = r["DSC_TP"] - base["DSC_TP"] if not np.isnan(r["DSC_TP"]) else float("nan")
        print(f"{r['config']:20s}  F1={r['F1']:.6f} ({f1_d:+.6f})  DSC_TP={r['DSC_TP']:.6f} ({dsc_d:+.6f})  DSC={r['DSC']:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
