#!/usr/bin/env python3
"""Convert Prostate158 T2 prostate cancer lesions into project NPZ files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_RAW = WORKSPACE / "external_datasets/raw/Prostate158_hf/data"
DEFAULT_OUT = WORKSPACE / "dataset/3D_external_npz/Prostate158"
PROMPT = "prostate cancer lesion on prostate MRI"


def normalize_uint8(volume: np.ndarray) -> np.ndarray:
    volume = np.asarray(volume, dtype=np.float32)
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return np.zeros_like(volume, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return np.zeros_like(volume, dtype=np.uint8)
    volume = np.clip((volume - lo) / (hi - lo), 0.0, 1.0)
    return (volume * 255.0).round().astype(np.uint8)


def load_nii(path: Path):
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32))
    spacing_xyz = tuple(float(x) for x in img.header.get_zooms()[:3])
    # NIfTI is x,y,z; project volumes are z,y,x.
    data_zyx = np.transpose(data, (2, 1, 0))
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=np.float64)
    return data_zyx, spacing_zyx


def iter_rows(csv_path: Path, split: str):
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["split"] = split
            yield row


def convert_case(raw_dir: Path, out_dir: Path, row: dict, include_empty: bool):
    image_rel = row.get("t2", "").strip()
    mask_rel = row.get("t2_tumor_reader1", "").strip()
    if not image_rel or not mask_rel:
        return None

    image_path = raw_dir / image_rel
    mask_path = raw_dir / mask_rel
    if not image_path.exists() or not mask_path.exists():
        return None

    image, spacing = load_nii(image_path)
    mask, _ = load_nii(mask_path)
    mask = (mask > 0).astype(np.uint8)
    if mask.sum() == 0 and not include_empty:
        return None

    split = row["split"]
    case_id = str(row["ID"]).zfill(3)
    filename = f"MR_Prostate158_Lesion_{split}_{case_id}.npz"
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    out_path = split_dir / filename

    np.savez_compressed(
        out_path,
        imgs=normalize_uint8(image),
        gts=mask,
        spacing=spacing,
        text_prompts={"1": PROMPT, "instance_label": 1},
    )
    return {
        "file": str(out_path.relative_to(WORKSPACE)),
        "filename": filename,
        "dataset": "MR_Prostate158-Lesion",
        "name": "prostate cancer lesion",
        "prompt": PROMPT,
        "split": split,
        "source_id": case_id,
        "positive_voxels": int(mask.sum()),
    }


def write_tsv(path: Path, rows: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--include-empty", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    rows = []
    for split in ["train", "valid", "test"]:
        csv_path = raw_dir / f"{split}.csv"
        if not csv_path.exists():
            continue
        for row in iter_rows(csv_path, split):
            converted = convert_case(raw_dir, out_dir, row, include_empty=args.include_empty)
            if converted:
                rows.append(converted)

    columns = ["file", "filename", "dataset", "name", "prompt", "split", "source_id", "positive_voxels"]
    write_tsv(out_dir / "prostate158_manifest.tsv", rows, columns)
    write_tsv(out_dir / "prostate158_train_manifest.tsv", [r for r in rows if r["split"] == "train"], columns)
    write_tsv(out_dir / "prostate158_val_manifest.tsv", [r for r in rows if r["split"] in {"valid", "test"}], columns)
    print({"converted": len(rows), "out_dir": str(out_dir)})


if __name__ == "__main__":
    main()
