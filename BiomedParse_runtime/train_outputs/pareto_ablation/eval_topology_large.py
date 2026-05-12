"""Large-scale topology postprocessing evaluation on 202 tumor cases."""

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
CACHE_DIR = WORKSPACE / "BiomedParse_runtime" / "train_outputs" / "pareto_ablation" / "topo_cache_large"


def get_val_cases():
    patterns = ('AbdTumor', 'Liver', 'Adrenal', 'HCC', 'QIN-PROSTATE', 'Prostate', 'RESECT')
    cases = []
    for c in sorted(VAL_IMG.glob("*.npz")):
        if any(p in c.name for p in patterns):
            d = np.load(c, allow_pickle=True)
            tp = d["text_prompts"].item()
            if int(tp.get("instance_label", 0)) > 0 and d["imgs"].shape[0] >= 3:
                cases.append(c.name)
    return cases


def cache_model_outputs(model, cases, device):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(cases):
        cache_file = CACHE_DIR / f"{Path(path).stem}.pkl"
        if cache_file.exists():
            continue
        img_path = VAL_IMG / path
        gt_path = VAL_GT / path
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
        mask_preds = output["predictions"]["pred_gmasks"]
        mask_preds = F.interpolate(mask_preds, size=(512, 512), mode="bicubic",
                                   align_corners=False, antialias=True)
        prob = mask_preds.sigmoid().squeeze(0).cpu()
        exist = output["predictions"]["object_existence"].sigmoid().squeeze(0).cpu()
        data = {"prob": prob, "exist": exist, "ids": ids,
                "pad_width": pad_width, "padded_size": padded_size,
                "valid_axis": valid_axis,
                "instance_label": int(text_prompts["instance_label"])}
        with open(cache_file, "wb") as f:
            pickle.dump(data, f)
        if (i + 1) % 20 == 0:
            print(f"  Cached {i + 1}/{len(cases)}", flush=True)


def eval_from_cache(case_name, topo_kwargs=None, threshold=0.5):
    cache_file = CACHE_DIR / f"{case_name}.pkl"
    with open(cache_file, "rb") as f:
        data = pickle.load(f)
    prob = data["prob"]
    exist = data["exist"]
    if prob.ndim == 3:
        prob = prob.unsqueeze(0)
    if exist.ndim == 1:
        exist = exist.unsqueeze(0)
    P = prob.shape[0]
    refined_masks = []
    for p in range(P):
        prob_p = prob[p]
        exist_p = exist[p]
        if topo_kwargs is not None:
            prob_np = prob_p.numpy()
            binary = topology_refine(prob_np, threshold=threshold, **topo_kwargs)
            mask_p = torch.from_numpy(binary).float()
        else:
            mask_p = (prob_p > threshold).float()
        mask_p = mask_p * (exist_p > threshold).float().unsqueeze(-1).unsqueeze(-1)
        refined_masks.append(mask_p)
    refined = torch.stack(refined_masks, dim=0)
    mask = merge_multiclass_masks(refined, data["ids"])
    mask = process_output(mask, data["pad_width"], data["padded_size"], data["valid_axis"])
    gt = np.load(VAL_GT / f"{case_name}.npz", allow_pickle=True)["gts"]
    return evaluate_segmentation(gt_npz=gt, seg_npz=mask,
                                 instance_label=data["instance_label"], class_ids=data["ids"])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    cases = get_val_cases()
    print(f"Cases: {len(cases)}")

    # Step 1: cache
    print("\n--- Caching model outputs ---")
    model = load_model(str(CKPT), "biomedparse_3D").to(device)
    cache_model_outputs(model, cases, device)
    del model
    torch.cuda.empty_cache()

    # Step 2: evaluate baseline vs rm_200vox
    configs = [
        {"name": "baseline", "topo": None},
        {"name": "rm_200vox", "topo": {"min_component_voxels": 200}},
    ]

    for cfg in configs:
        print(f"\n{'='*50}")
        print(f"Config: {cfg['name']}")
        rows = []
        for case in cases:
            name = Path(case).stem
            metric = eval_from_cache(name, topo_kwargs=cfg["topo"])
            metric["file"] = case
            rows.append(metric)

        valid = [r for r in rows if not np.isnan(r.get("F1", float("nan")))]
        f1_vals = [r["F1"] for r in valid]
        dsc_tp_vals = [r["DSC_TP"] for r in valid]
        f1 = float(np.mean(f1_vals))
        dsc_tp = float(np.mean(dsc_tp_vals))
        print(f"  F1={f1:.6f}  DSC_TP={dsc_tp:.6f}  valid={len(valid)}/{len(rows)}")
        # Per-pattern breakdown
        patterns = ["AbdTumor", "Adrenal", "HCC", "QIN-PROSTATE", "Prostate", "RESECT"]
        for pat in patterns:
            pat_rows = [r for r in rows if pat in r["file"] and not np.isnan(r.get("F1", float("nan")))]
            if pat_rows:
                pf1 = float(np.mean([r["F1"] for r in pat_rows]))
                pdsc = float(np.mean([r["DSC_TP"] for r in pat_rows]))
                print(f"    {pat}: n={len(pat_rows)} F1={pf1:.4f} DSC_TP={pdsc:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
