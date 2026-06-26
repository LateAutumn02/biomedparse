"""Visualize evenly sampled same-class references from compact indices.

For each indexed dataset with a matching held-out test volume, this script:
1. chooses one positive query slice and text prompt,
2. ranks all training reference slices containing the same class by cosine,
3. samples 10 ranks evenly from most similar to least similar,
4. writes a grid visualization and JSON metadata.

The class_id filter is hard. A lung prompt can only retrieve reference slices
whose indexed label_words contain that same lung class_id.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from PIL import Image, ImageDraw, ImageFont


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(BIO_ROOT))
sys.path.insert(0, str(TOOLS))

from build_reference_vector_index import build_backbone, embed_volume  # noqa: E402
from reference_vector_index import SliceVectorIndex  # noqa: E402


DEFAULT_INDEX_ROOT = WORKSPACE / "BiomedParse_runtime/reference_indices_compact"
DEFAULT_VAL_DIR = WORKSPACE / "dataset/3D_val_npz"
DEFAULT_GT_DIR = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text"
DEFAULT_OUTPUT = WORKSPACE / "BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626"
DEFAULT_CHECKPOINT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"


VAL_ALIASES = {
    "CT__CT_Lungs": ["CT_LungMasks"],
    "CT__CT_LungLesion": ["CT_LungLesions"],
    "MRI__MR_Heart_ACDC": ["MR_heart-ACDC", "MR_Heart_ACDC"],
    "MRI__MR_ISLES_DWI": ["MR_ISLES2022_DWI", "MR_ISLES_DWI"],
    "MRI__MR_ISLES_ADC": ["MR_ISLES2022_ADC", "MR_ISLES_ADC"],
    "MRI__MR_T1c_crossMoDA_Tumor_Cochlea": ["MR_T1c_crossMoDA"],
    "CT__CT_ThoracicOrgans-TCIA-LCTSC": ["CT_TCIA-LCTSC"],
    "CT__CT_TotalSeg-vertebrae": ["CT_totalseg-vertebrae", "CT_TotalSeg-vertebrae"],
    "MRI__MR_TotalSeg": ["MR_totalseg", "MR_TotalSeg"],
    "US3D__US_Low-limb-Leg": ["US_Low-limb"],
}


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def val_prefixes(index_name: str) -> list[str]:
    modality, dataset = index_name.split("__", 1)
    prefixes = [dataset, f"{modality}_{dataset}", dataset.replace("-", "_")]
    prefixes.extend(VAL_ALIASES.get(index_name, []))
    # The validation files usually use MR, not MRI.
    if modality == "MRI":
        prefixes.append(dataset)
    return list(dict.fromkeys(prefixes))


def matching_val_files(index_name: str, val_dir: Path, gt_dir: Path) -> list[Path]:
    prefixes = val_prefixes(index_name)
    files: list[Path] = []
    for prefix in prefixes:
        files.extend(sorted(val_dir.glob(f"{prefix}*.npz")))
    if files:
        return [path for path in dict.fromkeys(files) if (gt_dir / path.name).exists()]

    # Fallback for naming drift: use normalized substring matching.
    _, dataset = index_name.split("__", 1)
    keys = [normalize_name(dataset), normalize_name(index_name.replace("__", "_"))]
    matches = []
    for path in sorted(val_dir.glob("*.npz")):
        stem = normalize_name(path.stem)
        if any(key and key in stem for key in keys) and (gt_dir / path.name).exists():
            matches.append(path)
    return matches


def load_text_prompts(path: Path) -> dict[int, str]:
    with np.load(path, allow_pickle=True) as data:
        raw = data["text_prompts"]
        prompts = raw.item() if raw.shape == () else raw
    out: dict[int, str] = {}
    if isinstance(prompts, dict):
        for key, value in prompts.items():
            if str(key).isdigit():
                out[int(key)] = str(value)
    return out


def class_has_index_candidates(index: SliceVectorIndex, class_id: int) -> bool:
    class_id = int(class_id)
    if class_id <= 0 or class_id >= index.label_words.shape[1] * 64:
        return False
    word = class_id // 64
    bit = np.uint64(1) << np.uint64(class_id % 64)
    return bool(((index.label_words[:, word] & bit) != 0).any())


def choose_query(
    val_files: list[Path],
    gt_dir: Path,
    index: SliceVectorIndex,
) -> tuple[Path, int, int, str, np.ndarray, np.ndarray] | None:
    for image_path in val_files:
        gt_path = gt_dir / image_path.name
        prompts = load_text_prompts(image_path)
        if not prompts:
            continue
        with np.load(image_path, allow_pickle=True) as img_data, np.load(gt_path) as gt_data:
            images = img_data["imgs"]
            labels = gt_data["gts"]
        # Prefer the smallest available positive class id for deterministic output.
        for class_id in sorted(prompts):
            if not class_has_index_candidates(index, class_id):
                continue
            positives = np.flatnonzero(
                (labels == class_id).reshape(labels.shape[0], -1).any(axis=1)
            )
            if len(positives) == 0:
                continue
            center = int(positives[len(positives) // 2])
            return image_path, center, class_id, prompts[class_id], images, labels
    return None


def ranked_same_class(
    index: SliceVectorIndex,
    query_vector: np.ndarray,
    class_id: int,
) -> list[dict]:
    word = int(class_id) // 64
    bit = np.uint64(1) << np.uint64(int(class_id) % 64)
    candidate_ids = np.flatnonzero((index.label_words[:, word] & bit) != 0)
    if len(candidate_ids) == 0:
        return []
    query = np.asarray(query_vector, dtype=np.float32)
    query /= max(float(np.linalg.norm(query)), 1e-12)
    scores = np.asarray(index.vectors[candidate_ids], dtype=np.float32) @ query
    order = np.argsort(scores)[::-1]
    rows = []
    for rank, local_id in enumerate(order):
        row_id = int(candidate_ids[int(local_id)])
        file_id = int(index.file_ids[row_id])
        rows.append(
            {
                "rank": rank + 1,
                "score": float(scores[int(local_id)]),
                "file": index.files[file_id],
                "slice_id": int(index.slice_ids[row_id]),
                "row_id": row_id,
            }
        )
    return rows


def quantile_sample(rows: list[dict], count: int) -> list[dict]:
    if not rows:
        return []
    if len(rows) <= count:
        return rows
    positions = np.linspace(0, len(rows) - 1, count)
    indices = sorted({int(round(pos)) for pos in positions})
    # Preserve requested count despite duplicate rounding on small lists.
    cursor = 0
    while len(indices) < count and cursor < len(rows):
        if cursor not in indices:
            indices.append(cursor)
        cursor += 1
    indices = sorted(indices[:count])
    return [rows[index] for index in indices]


def normalize_slice(image: np.ndarray) -> np.ndarray:
    arr = image.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    return (arr * 255).astype(np.uint8)


def overlay_panel(
    image: np.ndarray,
    mask: np.ndarray,
    title: str,
    subtitle: str,
    size: int,
    color: tuple[int, int, int],
) -> Image.Image:
    base = normalize_slice(image)
    rgb = np.stack([base, base, base], axis=-1).astype(np.float32)
    mask_bool = mask.astype(bool)
    if mask_bool.any():
        overlay = np.zeros_like(rgb)
        overlay[..., 0] = color[0]
        overlay[..., 1] = color[1]
        overlay[..., 2] = color[2]
        rgb[mask_bool] = rgb[mask_bool] * 0.55 + overlay[mask_bool] * 0.45
    pil = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize(
        (size, size), Image.BILINEAR
    )
    panel = Image.new("RGB", (size, size + 48), "white")
    panel.paste(pil, (0, 0))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    draw.text((4, size + 4), title[:48], fill=(0, 0, 0), font=font)
    draw.text((4, size + 24), subtitle[:60], fill=(80, 80, 80), font=font)
    return panel


def make_grid(
    query_panel: Image.Image,
    ref_panels: list[Image.Image],
    output_path: Path,
    columns: int,
) -> None:
    panels = [query_panel] + ref_panels
    w, h = panels[0].size
    rows = math.ceil(len(panels) / columns)
    canvas = Image.new("RGB", (columns * w, rows * h), (245, 245, 245))
    for i, panel in enumerate(panels):
        canvas.paste(panel, ((i % columns) * w, (i // columns) * h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def visualize_dataset(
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
    query_path, query_slice, class_id, prompt, images, labels = chosen
    pixel_mean, pixel_std = normalization
    vectors = embed_volume(
        backbone,
        images,
        args.image_size,
        args.batch_size,
        device,
        pixel_mean,
        pixel_std,
        args.amp,
    )
    ranked = ranked_same_class(index, vectors[query_slice], class_id)
    sampled = quantile_sample(ranked, args.refs_per_dataset)
    if not sampled:
        return {"dataset": index_name, "status": "skipped", "reason": "no ranked references"}

    dataset_out = args.output_dir / index_name
    ref_panels = []
    metadata_rows = []
    for i, row in enumerate(sampled, start=1):
        ref_path = Path(row["file"])
        with np.load(ref_path) as data:
            ref_images = data["imgs"]
            ref_labels = data["gts"]
        z = int(row["slice_id"])
        ref_mask = ref_labels[z] == class_id
        title = f"ref {i:02d} rank {row['rank']}/{len(ranked)}"
        subtitle = f"score {row['score']:.4f} z={z}"
        ref_panels.append(
            overlay_panel(
                ref_images[z],
                ref_mask,
                title,
                subtitle,
                args.panel_size,
                color=(255, 64, 64),
            )
        )
        metadata_rows.append(
            {
                "slot": i,
                "rank": row["rank"],
                "score": row["score"],
                "file": str(ref_path),
                "slice_id": z,
            }
        )

    query_panel = overlay_panel(
        images[query_slice],
        labels[query_slice] == class_id,
        "QUERY",
        f"class {class_id} z={query_slice}",
        args.panel_size,
        color=(64, 200, 64),
    )
    grid_path = dataset_out / "multi_ref_quantile_grid.png"
    make_grid(query_panel, ref_panels, grid_path, columns=args.columns)
    meta = {
        "dataset": index_name,
        "status": "ok",
        "prompt": prompt,
        "class_id": class_id,
        "query_file": str(query_path),
        "query_slice": query_slice,
        "num_same_class_candidates": len(ranked),
        "sampling": "even ranks from most similar to least similar within same class_id",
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
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--refs-per-dataset", type=int, default=10)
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
    GlobalHydra.instance().clear()
    backbone, pixel_mean, pixel_std = build_backbone(args.checkpoint, device)
    summary = []
    for index_dir in index_dirs:
        print(json.dumps({"start": index_dir.name}, ensure_ascii=False), flush=True)
        try:
            item = visualize_dataset(
                index_dir,
                args,
                backbone,
                (pixel_mean, pixel_std),
                device,
            )
        except Exception as exc:  # Keep long batch runs from stopping.
            item = {
                "dataset": index_dir.name,
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        summary.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    ok = [row for row in summary if row.get("status") == "ok"]
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "datasets_total": len(summary),
                "datasets_ok": len(ok),
                "summary": str(args.output_dir / "summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
