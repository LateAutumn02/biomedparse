"""Prototype an uncertainty-aware conservative Parse/expert router.

The router uses only inference-time mask/probability statistics. Dataset names,
filenames, modalities, and ground-truth labels are not input features.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage


WORKSPACE = Path(__file__).resolve().parents[2]
ROOT = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research"
OUT = ROOT / "conservative_expert_router"

EXPERIMENTS = {
    "wmh_flair": ROOT / "wmh_flair_parse_candidate_fusion",
    "ct_lung": ROOT / "cross_dataset_parse_candidate_fusion/ct_lung_zero_tune",
    "ct_lnq": ROOT / "cross_dataset_parse_candidate_fusion/ct_lnq_zero_tune",
}

FEATURE_NAMES = [
    "log_parse_voxels",
    "log_candidate_voxels",
    "log_volume_ratio",
    "parse_component_count",
    "candidate_component_count",
    "candidate_supported_fraction",
    "parse_covered_fraction",
    "mask_iou",
    "candidate_probability_mean",
    "candidate_probability_p95",
    "candidate_high_conf_fraction",
    "candidate_entropy",
]


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def safe_fraction(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def extract_features(parse_mask: np.ndarray, probability: np.ndarray) -> np.ndarray:
    parse_binary = parse_mask > 0
    candidate = probability >= 0.55
    parse_voxels = int(parse_binary.sum())
    candidate_voxels = int(candidate.sum())
    intersection = int((parse_binary & candidate).sum())
    union = int((parse_binary | candidate).sum())
    supported = ndimage.binary_dilation(parse_binary, iterations=1)
    parse_components = int(ndimage.label(parse_binary)[1])
    candidate_components = int(ndimage.label(candidate)[1])
    clipped = np.clip(probability.astype(np.float32), 1e-6, 1.0 - 1e-6)
    entropy = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
    return np.array(
        [
            np.log1p(parse_voxels),
            np.log1p(candidate_voxels),
            np.log((candidate_voxels + 1.0) / (parse_voxels + 1.0)),
            np.log1p(parse_components),
            np.log1p(candidate_components),
            safe_fraction((candidate & supported).sum(), candidate_voxels),
            safe_fraction(intersection, parse_voxels),
            safe_fraction(intersection, union),
            float(probability.mean()),
            float(np.quantile(probability, 0.95)),
            float((probability >= 0.90).mean()),
            float(entropy.mean()),
        ],
        dtype=np.float64,
    )


def load_rows():
    rows = []
    for task, root in EXPERIMENTS.items():
        results = read_jsonl(root / "fusion_results.jsonl")
        parse_dir = root / "cache/parse"
        probability_dir = root / "cache/candidate_probability"
        for result in results:
            filename = result["file"]
            parse_mask = np.load(parse_dir / filename, allow_pickle=True)["segs"]
            probability = np.load(
                probability_dir / filename, allow_pickle=True
            )["probability"].astype(np.float32)
            rows.append(
                {
                    "task": task,
                    **result,
                    "features": extract_features(parse_mask, probability),
                    "gain": float(result["fused_f1"] - result["parse_f1"]),
                }
            )
    return rows


def fit_ridge(x: np.ndarray, y: np.ndarray, l2: float):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    z = (x - mean) / scale
    design = np.concatenate([np.ones((len(z), 1)), z], axis=1)
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + l2 * penalty, design.T @ y)
    return mean, scale, weights


def predict(model, x: np.ndarray):
    mean, scale, weights = model
    z = (x - mean) / scale
    design = np.concatenate([np.ones((len(z), 1)), z], axis=1)
    return design @ weights


def selected_mean(rows, scores, threshold):
    values = [
        row["fused_f1"] if score >= threshold else row["parse_f1"]
        for row, score in zip(rows, scores)
    ]
    regressions = sum(
        score >= threshold and row["fused_f1"] < row["parse_f1"]
        for row, score in zip(rows, scores)
    )
    return float(np.mean(values)), regressions


def choose_model(train_rows):
    x = np.stack([row["features"] for row in train_rows])
    y = np.array([row["gain"] for row in train_rows])
    best = None
    for l2 in [0.1, 1.0, 10.0, 100.0]:
        model = fit_ridge(x, y, l2)
        scores = predict(model, x)
        for threshold in np.linspace(0.0, 0.25, 51):
            mean_f1, regressions = selected_mean(train_rows, scores, threshold)
            # Penalize routing into a known regression on calibration data.
            objective = mean_f1 - 0.02 * regressions
            candidate = (objective, mean_f1, -regressions, -threshold, l2, model, threshold)
            if best is None or candidate[:4] > best[:4]:
                best = candidate
    return best[5], best[6], best[4]


def summarize(rows, scores, threshold):
    selected = []
    for row, score in zip(rows, scores):
        use_expert = bool(score >= threshold)
        selected.append(
            {
                "file": row["file"],
                "task": row["task"],
                "split": row["split"],
                "predicted_gain": float(score),
                "use_expert": use_expert,
                "parse_f1": row["parse_f1"],
                "fused_f1": row["fused_f1"],
                "routed_f1": row["fused_f1"] if use_expert else row["parse_f1"],
                "parse_dsc_tp": row["parse_dsc_tp"],
                "fused_dsc_tp": row["fused_dsc_tp"],
                "routed_dsc_tp": row["fused_dsc_tp"] if use_expert else row["parse_dsc_tp"],
            }
        )
    return selected


def aggregate(rows):
    return {
        "n": len(rows),
        "parse_f1": float(np.mean([row["parse_f1"] for row in rows])),
        "expert_f1": float(np.mean([row["fused_f1"] for row in rows])),
        "routed_f1": float(np.mean([row["routed_f1"] for row in rows])),
        "oracle_f1": float(np.mean([max(row["parse_f1"], row["fused_f1"]) for row in rows])),
        "routed_f1_delta": float(
            np.mean([row["routed_f1"] - row["parse_f1"] for row in rows])
        ),
        "parse_dsc_tp": float(np.mean([row["parse_dsc_tp"] for row in rows])),
        "routed_dsc_tp": float(np.mean([row["routed_dsc_tp"] for row in rows])),
        "routed_dsc_tp_delta": float(
            np.mean([row["routed_dsc_tp"] - row["parse_dsc_tp"] for row in rows])
        ),
        "expert_usage": int(sum(row["use_expert"] for row in rows)),
        "regressed_cases": int(
            sum(row["routed_f1"] < row["parse_f1"] for row in rows)
        ),
        "improved_cases": int(
            sum(row["routed_f1"] > row["parse_f1"] for row in rows)
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    train_rows = [row for row in rows if row["split"] == "calibration"]
    test_rows = [row for row in rows if row["split"] == "test"]
    _, _, selected_l2 = choose_model(train_rows)
    # Conservative routing uses a lower confidence bound over bootstrap
    # regressors. An expert is activated only when its predicted gain remains
    # positive under calibration-set resampling.
    l2 = max(1.0, selected_l2)
    threshold = 0.0
    lower_quantile = 0.05
    bootstrap_samples = 500
    rng = np.random.default_rng(42)
    train_x = np.stack([row["features"] for row in train_rows])
    train_y = np.array([row["gain"] for row in train_rows])
    test_x = np.stack([row["features"] for row in test_rows])
    train_predictions = []
    test_predictions = []
    for _ in range(bootstrap_samples):
        indices = rng.integers(0, len(train_rows), len(train_rows))
        model = fit_ridge(train_x[indices], train_y[indices], l2)
        train_predictions.append(predict(model, train_x))
        test_predictions.append(predict(model, test_x))
    train_scores = np.quantile(
        np.stack(train_predictions), lower_quantile, axis=0
    )
    test_scores = np.quantile(np.stack(test_predictions), lower_quantile, axis=0)
    selected = summarize(train_rows, train_scores, threshold) + summarize(
        test_rows, test_scores, threshold
    )

    summary = {
        "method": "uncertainty-aware conservative expert routing",
        "uses_dataset_identity": False,
        "feature_names": FEATURE_NAMES,
        "ridge_l2": l2,
        "bootstrap_samples": bootstrap_samples,
        "lower_confidence_quantile": lower_quantile,
        "routing_threshold": threshold,
        "calibration": aggregate([row for row in selected if row["split"] == "calibration"]),
        "held_out_all": aggregate([row for row in selected if row["split"] == "test"]),
        "held_out_by_task": {
            task: aggregate(
                [
                    row
                    for row in selected
                    if row["split"] == "test" and row["task"] == task
                ]
            )
            for task in EXPERIMENTS
        },
    }
    with (OUT / "router_results.jsonl").open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUT / "router_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
