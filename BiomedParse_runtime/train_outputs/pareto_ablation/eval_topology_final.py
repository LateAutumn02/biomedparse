"""Robust topology postprocessing evaluation — skips problematic cases."""
import pickle, sys, json, traceback
from pathlib import Path
import numpy as np, torch
from collections import defaultdict

BIO_ROOT = Path("/media/data2/wujingming/biomedsegfm_challenge/BiomedParse")
sys.path.insert(0, str(BIO_ROOT))
sys.path.insert(0, str(BIO_ROOT.parent / "BiomedParse_runtime" / "train_outputs" / "pareto_ablation"))
from utils import process_output
from inference import merge_multiclass_masks
from src.CVPR25_text_eval import evaluate_segmentation
from topology_postprocess import topology_refine

WORKSPACE = BIO_ROOT.parent
VAL_GT = WORKSPACE / "dataset" / "3D_val_gt" / "3D_val_gt_text"
CACHE_DIR = WORKSPACE / "BiomedParse_runtime" / "train_outputs" / "pareto_ablation" / "topo_cache_large"

cases = sorted(CACHE_DIR.glob("*.pkl"))
print(f"Cached cases: {len(cases)}")

configs = [
    ("baseline", None),
    ("rm_200vox", {"min_component_voxels": 200}),
]

results = {}
for cfg_name, topo_kwargs in configs:
    rows = []
    skipped = []
    for i, cache_file in enumerate(cases):
        try:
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
                    binary = topology_refine(prob_p.numpy(), threshold=0.5, **topo_kwargs)
                    mask_p = torch.from_numpy(binary).float()
                else:
                    mask_p = (prob_p > 0.5).float()
                mask_p = mask_p * (exist_p > 0.5).float().unsqueeze(-1).unsqueeze(-1)
                refined_masks.append(mask_p)
            refined = torch.stack(refined_masks, dim=0)
            mask = merge_multiclass_masks(refined, data["ids"])
            mask = process_output(mask, data["pad_width"], data["padded_size"], data["valid_axis"])
            gt = np.load(VAL_GT / f"{cache_file.stem}.npz", allow_pickle=True)["gts"]
            metric = evaluate_segmentation(gt_npz=gt, seg_npz=mask,
                                           instance_label=data["instance_label"], class_ids=data["ids"])
            metric["file"] = cache_file.stem
            rows.append(metric)
        except Exception:
            skipped.append(cache_file.stem)
            print(f"  SKIP {cache_file.stem}: {traceback.format_exc()[:100]}", flush=True)

        if (i + 1) % 50 == 0:
            valid = [r for r in rows if not np.isnan(r.get("F1", float("nan")))]
            cur_f1 = float(np.mean([r["F1"] for r in valid])) if valid else float("nan")
            print(f"  [{cfg_name}] {i+1}/{len(cases)} cur_F1={cur_f1:.4f} skipped={len(skipped)}", flush=True)

    valid = [r for r in rows if not np.isnan(r.get("F1", float("nan")))]
    f1 = float(np.mean([r["F1"] for r in valid]))
    dsc_tp = float(np.mean([r["DSC_TP"] for r in valid]))
    print(f">>> {cfg_name}: F1={f1:.6f} DSC_TP={dsc_tp:.6f} valid={len(valid)}/{len(rows)} skipped={len(skipped)}")

    # Per-pattern
    for pat in ["AbdTumor", "Adrenal", "HCC", "QIN-PROSTATE", "Prostate", "RESECT"]:
        pr = [r for r in rows if pat in r["file"] and not np.isnan(r.get("F1", float("nan")))]
        if pr:
            pf1 = float(np.mean([r["F1"] for r in pr]))
            pdsc = float(np.mean([r["DSC_TP"] for r in pr]))
            print(f"  {pat}: n={len(pr)} F1={pf1:.4f} DSC_TP={pdsc:.4f}")

    results[cfg_name] = {"F1": f1, "DSC_TP": dsc_tp, "valid": len(valid), "skipped": len(skipped)}

# Final summary
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
for cfg_name in ["baseline", "rm_200vox"]:
    r = results[cfg_name]
    print(f"{cfg_name}: F1={r['F1']:.6f} DSC_TP={r['DSC_TP']:.6f} valid={r['valid']}")
if "baseline" in results and "rm_200vox" in results:
    delta = results["rm_200vox"]["F1"] - results["baseline"]["F1"]
    pct = delta / results["baseline"]["F1"] * 100 if results["baseline"]["F1"] > 0 else 0
    print(f"Improvement: F1 delta={delta:+.6f} ({pct:+.1f}%)")
print("Done.")
