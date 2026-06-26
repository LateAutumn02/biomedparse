"""Analyze whether indexed reference targets are spatially fixed or mobile.

The analysis is intentionally based on training reference masks only. It does
not use query/test GT for retrieval or model input. For each dataset visualized
by visualize_multi_ref_retrieval.py, it reads the selected prompt/class_id and
measures how much that target's mask centroid and size vary across the indexed
training reference bank.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from reference_vector_index import SliceVectorIndex  # noqa: E402


DEFAULT_INDEX_ROOT = WORKSPACE / "BiomedParse_runtime/reference_indices_compact"
DEFAULT_MULTI_REF_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626"
DEFAULT_OUTPUT_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/reference_spatial_stability_20260626"


def class_candidate_rows(index: SliceVectorIndex, class_id: int) -> np.ndarray:
    word = int(class_id) // 64
    bit = np.uint64(1) << np.uint64(int(class_id) % 64)
    return np.flatnonzero((index.label_words[:, word] & bit) != 0)


def sample_rows(rows: np.ndarray, max_samples: int) -> np.ndarray:
    if max_samples <= 0 or len(rows) <= max_samples:
        return rows
    positions = np.linspace(0, len(rows) - 1, max_samples)
    return rows[np.unique(np.round(positions).astype(int))]


def sample_rows_by_file(
    index: SliceVectorIndex,
    rows: np.ndarray,
    max_files: int,
    max_slices_per_file: int,
) -> np.ndarray:
    grouped: dict[int, list[int]] = defaultdict(list)
    for row_id in rows:
        grouped[int(index.file_ids[int(row_id)])].append(int(row_id))
    file_ids = sorted(grouped)
    if max_files > 0 and len(file_ids) > max_files:
        positions = np.linspace(0, len(file_ids) - 1, max_files)
        file_ids = [file_ids[int(round(pos))] for pos in positions]
    sampled: list[int] = []
    for file_id in file_ids:
        file_rows = sorted(grouped[file_id], key=lambda r: int(index.slice_ids[int(r)]))
        if max_slices_per_file > 0 and len(file_rows) > max_slices_per_file:
            positions = np.linspace(0, len(file_rows) - 1, max_slices_per_file)
            file_rows = [file_rows[int(round(pos))] for pos in positions]
        sampled.extend(file_rows)
    return np.asarray(sampled, dtype=np.int64)


def mask_stats(mask: np.ndarray, z: int, depth: int) -> dict | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return {
        "cx": float((xs.mean() + 0.5) / max(w, 1)),
        "cy": float((ys.mean() + 0.5) / max(h, 1)),
        "cz": float((z + 0.5) / max(depth, 1)),
        "bw": float((x1 - x0 + 1) / max(w, 1)),
        "bh": float((y1 - y0 + 1) / max(h, 1)),
        "area": float(len(xs) / max(h * w, 1)),
    }


def collect_stats(index: SliceVectorIndex, class_id: int, rows: np.ndarray) -> list[dict]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for row_id in rows:
        grouped[int(index.file_ids[int(row_id)])].append(int(row_id))

    stats: list[dict] = []
    for file_id, row_ids in grouped.items():
        path = Path(index.files[file_id])
        if not path.exists():
            continue
        try:
            with np.load(path) as data:
                labels = data["gts"]
        except Exception:
            continue
        depth = labels.shape[0]
        for row_id in row_ids:
            z = int(index.slice_ids[row_id])
            if z < 0 or z >= depth:
                continue
            item = mask_stats(labels[z] == class_id, z, depth)
            if item is None:
                continue
            item.update({"file": str(path), "slice_id": z, "row_id": int(row_id)})
            stats.append(item)
    return stats


def robust_spread(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    q25, q75 = np.percentile(values, [25, 75])
    return float(q75 - q25)


def score_stability(stats: list[dict]) -> dict:
    if not stats:
        return {
            "num_masks": 0,
            "fixedness": 0.0,
            "mobility": 1.0,
            "category": "insufficient",
        }

    cx = np.asarray([s["cx"] for s in stats], dtype=np.float32)
    cy = np.asarray([s["cy"] for s in stats], dtype=np.float32)
    cz = np.asarray([s["cz"] for s in stats], dtype=np.float32)
    area = np.asarray([s["area"] for s in stats], dtype=np.float32)
    bw = np.asarray([s["bw"] for s in stats], dtype=np.float32)
    bh = np.asarray([s["bh"] for s in stats], dtype=np.float32)

    med_xy = np.asarray([np.median(cx), np.median(cy)], dtype=np.float32)
    dxy = np.sqrt((cx - med_xy[0]) ** 2 + (cy - med_xy[1]) ** 2)
    xy_iqr = robust_spread(dxy)
    z_iqr = robust_spread(cz)
    area_cv = float(np.std(area) / max(float(np.mean(area)), 1e-6))
    size_cv = float(
        0.5
        * (
            np.std(bw) / max(float(np.mean(bw)), 1e-6)
            + np.std(bh) / max(float(np.mean(bh)), 1e-6)
        )
    )

    # Convert raw normalized dispersion into [0, 1]. A 0.25 normalized XY IQR
    # already means the target moves across a large part of the field of view.
    xy_mobility = min(xy_iqr / 0.25, 1.0)
    z_mobility = min(z_iqr / 0.35, 1.0)
    size_mobility = min(0.5 * area_cv + 0.5 * size_cv, 1.0)
    mobility = float(np.clip(0.65 * xy_mobility + 0.25 * z_mobility + 0.10 * size_mobility, 0, 1))
    fixedness = float(1.0 - mobility)

    if fixedness >= 0.70:
        category = "fixed-position"
    elif fixedness <= 0.45:
        category = "mobile/variable"
    else:
        category = "mixed"

    return {
        "num_masks": len(stats),
        "fixedness": fixedness,
        "mobility": mobility,
        "category": category,
        "centroid_x_median": float(np.median(cx)),
        "centroid_y_median": float(np.median(cy)),
        "centroid_z_median": float(np.median(cz)),
        "xy_distance_iqr": float(xy_iqr),
        "z_iqr": float(z_iqr),
        "area_mean": float(np.mean(area)),
        "area_cv": area_cv,
        "size_cv": size_cv,
    }


def load_multi_ref_metadata(multi_ref_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(multi_ref_dir.glob("*/metadata.json")):
        with path.open("r", encoding="utf-8") as f:
            item = json.load(f)
        if item.get("status") == "ok":
            rows.append(item)
    return rows


def format_float(value: object, digits: int = 3) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def write_report(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "spatial_stability.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "dataset",
        "class_id",
        "prompt",
        "category",
        "fixedness",
        "mobility",
        "num_masks",
        "num_index_candidates",
        "xy_distance_iqr",
        "z_iqr",
        "area_mean",
        "area_cv",
        "size_cv",
    ]
    with (output_dir / "spatial_stability.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    sorted_rows = sorted(rows, key=lambda r: r.get("fixedness", 0.0), reverse=True)
    lines = [
        "# Reference Spatial Stability Analysis",
        "",
        "This analyzes the prompt/class used in the 10-reference visualization run.",
        "Scores are computed from training reference masks only, not from test/query GT.",
        "",
        "| Dataset | Prompt | Type | Fixedness | Mobility | Masks | XY IQR | Z IQR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted_rows:
        prompt = str(row.get("prompt", "")).replace("|", "/")
        if len(prompt) > 56:
            prompt = prompt[:53] + "..."
        lines.append(
            "| {dataset} | {prompt} | {category} | {fixedness} | {mobility} | {num_masks} | {xy} | {z} |".format(
                dataset=row.get("dataset", ""),
                prompt=prompt,
                category=row.get("category", ""),
                fixedness=format_float(row.get("fixedness", 0.0)),
                mobility=format_float(row.get("mobility", 0.0)),
                num_masks=row.get("num_masks", 0),
                xy=format_float(row.get("xy_distance_iqr", 0.0)),
                z=format_float(row.get("z_iqr", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- fixedness close to 1: spatial prior can be weighted higher.",
            "- mobility close to 1: rely more on reference appearance/prototype; position prior should be weak.",
            "- mixed: use a moderate spatial prior with reliability gating.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument("--multi-ref-dir", type=Path, default=DEFAULT_MULTI_REF_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--max-files", type=int, default=80)
    parser.add_argument("--max-slices-per-file", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_multi_ref_metadata(args.multi_ref_dir)
    results: list[dict] = []
    for item in metadata:
        dataset = item["dataset"]
        class_id = int(item["class_id"])
        index_dir = args.index_root / dataset
        if not index_dir.exists():
            continue
        print(json.dumps({"start": dataset, "class_id": class_id}, ensure_ascii=False), flush=True)
        index = SliceVectorIndex(index_dir)
        candidates = class_candidate_rows(index, class_id)
        rows = sample_rows_by_file(
            index,
            candidates,
            args.max_files,
            args.max_slices_per_file,
        )
        rows = sample_rows(rows, args.max_samples)
        stats = collect_stats(index, class_id, rows)
        score = score_stability(stats)
        score.update(
            {
                "dataset": dataset,
                "class_id": class_id,
                "prompt": item.get("prompt", ""),
                "num_index_candidates": int(len(candidates)),
                "num_sampled_candidates": int(len(rows)),
            }
        )
        results.append(score)
        print(json.dumps(score, ensure_ascii=False), flush=True)
    write_report(results, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "num_targets": len(results),
                "report": str(args.output_dir / "REPORT.md"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
