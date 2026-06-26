"""Visualize target-aware multi-reference retrieval.

This is an oracle analysis tool: query target features are pooled from the
held-out GT mask, and reference target features are pooled from training GT
masks. It is meant to inspect whether target-region matching changes the
reference ordering compared with full-image GAP retrieval.

For runtime reasons the first version re-ranks a same-class candidate pool
sampled across the full-image ranking, instead of rebuilding a dense
mask-pooled index for every training slice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(BIO_ROOT))
sys.path.insert(0, str(TOOLS))

from build_reference_vector_index import build_backbone  # noqa: E402
from reference_vector_index import SliceVectorIndex  # noqa: E402
from visualize_multi_ref_retrieval import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_GT_DIR,
    DEFAULT_INDEX_ROOT,
    DEFAULT_VAL_DIR,
    choose_query,
    make_grid,
    matching_val_files,
    overlay_panel,
    quantile_sample,
    ranked_same_class,
)


DEFAULT_OUTPUT = (
    WORKSPACE / "BiomedParse_runtime/eval_outputs/target_aware_ref_retrieval_20260626"
)


def pack_single_25d(volume: np.ndarray, center: int) -> torch.Tensor:
    z0 = max(center - 1, 0)
    z2 = min(center + 1, volume.shape[0] - 1)
    packed = np.stack([volume[z0], volume[center], volume[z2]], axis=0)
    return torch.from_numpy(packed.astype(np.float32)).unsqueeze(0)


def mask_pooled_feature(
    backbone,
    volume: np.ndarray,
    labels: np.ndarray,
    center: int,
    class_id: int,
    image_size: int,
    pixel_mean: float,
    pixel_std: float,
    device: torch.device,
    amp: str,
) -> np.ndarray | None:
    image = pack_single_25d(volume, center).to(device)
    image = F.interpolate(
        image,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    image = (image - pixel_mean) / pixel_std
    mask = torch.from_numpy((labels[center] == class_id).astype(np.float32))[
        None, None
    ].to(device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=dtype is not None and device.type == "cuda",
        ):
            feature = backbone(image)["res5"].float()
        # Use area downsampling instead of nearest. At res5 resolution a small
        # target can vanish with nearest sampling, while soft area weights still
        # preserve its contribution for oracle target-aware pooling.
        mask = F.interpolate(mask, size=feature.shape[-2:], mode="area")
        denom = mask.sum(dim=(-1, -2)).clamp_min(1.0)
        pooled = (feature * mask).sum(dim=(-1, -2)) / denom
        if float(mask.sum().item()) <= 0:
            return None
        pooled = F.normalize(pooled, dim=1)
    return pooled[0].cpu().numpy().astype(np.float32)


def gap_feature(
    backbone,
    volume: np.ndarray,
    center: int,
    image_size: int,
    pixel_mean: float,
    pixel_std: float,
    device: torch.device,
    amp: str,
) -> np.ndarray:
    image = pack_single_25d(volume, center).to(device)
    image = F.interpolate(
        image,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    image = (image - pixel_mean) / pixel_std
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=dtype is not None and device.type == "cuda",
        ):
            feature = backbone(image)["res5"].float()
        pooled = F.normalize(feature.mean(dim=(-1, -2)), dim=1)
    return pooled[0].cpu().numpy().astype(np.float32)


def candidate_pool_from_global_rank(rows: list[dict], pool_size: int) -> list[dict]:
    if len(rows) <= pool_size:
        return rows
    positions = np.linspace(0, len(rows) - 1, pool_size)
    indices = sorted({int(round(pos)) for pos in positions})
    cursor = 0
    while len(indices) < pool_size and cursor < len(rows):
        if cursor not in indices:
            indices.append(cursor)
        cursor += 1
    return [rows[index] for index in sorted(indices[:pool_size])]


def target_rerank_dataset(
    index_dir: Path,
    args,
    backbone,
    normalization,
    device: torch.device,
) -> dict:
    index_name = index_dir.name
    index = SliceVectorIndex(index_dir)
    val_files = matching_val_files(index_name, args.val_dir, args.gt_dir)
    if not val_files:
        return {"dataset": index_name, "status": "skipped", "reason": "no matching test files"}

    chosen = choose_query(val_files, args.gt_dir, index)
    if chosen is None:
        return {
            "dataset": index_name,
            "status": "skipped",
            "reason": "no positive query class also present in index",
            "matched_test_files": len(val_files),
        }
    query_path, query_slice, class_id, prompt, query_images, query_labels = chosen
    pixel_mean, pixel_std = normalization
    query_feature = mask_pooled_feature(
        backbone,
        query_images,
        query_labels,
        query_slice,
        class_id,
        args.image_size,
        pixel_mean,
        pixel_std,
        device,
        args.amp,
    )
    if query_feature is None:
        return {"dataset": index_name, "status": "skipped", "reason": "empty query target mask"}

    # Global rank is used only to create a diverse same-class candidate pool.
    # The final ordering below is based on mask-pooled target features.
    query_gap = gap_feature(
        backbone,
        query_images,
        query_slice,
        args.image_size,
        pixel_mean,
        pixel_std,
        device,
        args.amp,
    )
    ranked = ranked_same_class(index, query_gap, class_id)
    pool = candidate_pool_from_global_rank(ranked, args.candidate_pool)

    scored = []
    feature_cache: dict[tuple[str, int], np.ndarray | None] = {}
    for row in pool:
        key = (row["file"], int(row["slice_id"]))
        if key not in feature_cache:
            with np.load(row["file"]) as data:
                ref_images = data["imgs"]
                ref_labels = data["gts"]
            feature_cache[key] = mask_pooled_feature(
                backbone,
                ref_images,
                ref_labels,
                int(row["slice_id"]),
                class_id,
                args.image_size,
                pixel_mean,
                pixel_std,
                device,
                args.amp,
            )
        ref_feature = feature_cache[key]
        if ref_feature is None:
            continue
        target_score = float(ref_feature @ query_feature)
        item = dict(row)
        item["target_score"] = target_score
        scored.append(item)

    if not scored:
        return {"dataset": index_name, "status": "skipped", "reason": "no valid target features"}
    scored.sort(key=lambda item: item["target_score"], reverse=True)
    for rank, row in enumerate(scored, start=1):
        row["target_rank"] = rank
    sampled = quantile_sample(scored, args.refs_per_dataset)

    dataset_out = args.output_dir / index_name
    ref_panels = []
    metadata_rows = []
    for i, row in enumerate(sampled, start=1):
        with np.load(row["file"]) as data:
            ref_images = data["imgs"]
            ref_labels = data["gts"]
        z = int(row["slice_id"])
        title = f"ref {i:02d} target-rank {row['target_rank']}/{len(scored)}"
        subtitle = (
            f"target {row['target_score']:.4f} global-rank {row['rank']}"
        )
        ref_panels.append(
            overlay_panel(
                ref_images[z],
                ref_labels[z] == class_id,
                title,
                subtitle,
                args.panel_size,
                color=(255, 64, 64),
            )
        )
        metadata_rows.append(
            {
                "slot": i,
                "target_rank": row["target_rank"],
                "target_score": row["target_score"],
                "global_rank": row["rank"],
                "global_score": row["score"],
                "file": row["file"],
                "slice_id": z,
            }
        )

    query_panel = overlay_panel(
        query_images[query_slice],
        query_labels[query_slice] == class_id,
        "QUERY",
        f"class {class_id} z={query_slice}",
        args.panel_size,
        color=(64, 200, 64),
    )
    grid_path = dataset_out / "target_aware_quantile_grid.png"
    make_grid(query_panel, ref_panels, grid_path, columns=args.columns)
    meta = {
        "dataset": index_name,
        "status": "ok",
        "prompt": prompt,
        "class_id": class_id,
        "query_file": str(query_path),
        "query_slice": query_slice,
        "candidate_pool": len(pool),
        "valid_target_candidates": len(scored),
        "sampling": "even ranks from most target-similar to least target-similar within a same-class candidate pool",
        "candidate_pool_note": "pool is sampled across the same-class full-image ranking for runtime control",
        "grid": str(grid_path),
        "references": metadata_rows,
    }
    dataset_out.mkdir(parents=True, exist_ok=True)
    with (dataset_out / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument("--val-dir", type=Path, default=DEFAULT_VAL_DIR)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--refs-per-dataset", type=int, default=10)
    parser.add_argument("--candidate-pool", type=int, default=128)
    parser.add_argument("--panel-size", type=int, default=160)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--max-datasets", type=int, default=0)
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_dirs = sorted(
        path for path in args.index_root.iterdir() if (path / "manifest.json").exists()
    )
    if args.dataset:
        wanted = set(args.dataset)
        index_dirs = [path for path in index_dirs if path.name in wanted]
    if args.max_datasets > 0:
        index_dirs = index_dirs[: args.max_datasets]
    if not index_dirs:
        raise SystemExit("No index directories selected")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    backbone, pixel_mean, pixel_std = build_backbone(args.checkpoint, device)
    summary = []
    for index_dir in index_dirs:
        print(json.dumps({"start": index_dir.name}, ensure_ascii=False), flush=True)
        try:
            item = target_rerank_dataset(
                index_dir,
                args,
                backbone,
                (pixel_mean, pixel_std),
                device,
            )
        except Exception as exc:
            item = {
                "dataset": index_dir.name,
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        summary.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "datasets_total": len(summary),
                "datasets_ok": sum(1 for row in summary if row.get("status") == "ok"),
                "summary": str(args.output_dir / "summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
