"""Build a tumor/lesion fine-tuning manifest for BiomedParse.

Training NPZ files do not carry text_prompts, so fine-tuning needs a stable
mapping from dataset/file names to a lesion-oriented prompt. This manifest is
the first reproducible input for problem 2 experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_ROOT = WORKSPACE / "dataset/3D_train_npz_all"
DEFAULT_OUT_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research"


DATASET_RULES = [
    ("CT_AbdTumor", "abdominal lesion in CT"),
    ("CT_LungLesions", "lung lesion in CT"),
    ("CT_LNQ", "lymph node lesion in CT"),
    ("CT_GTVpEnhance", "head-neck cancer in contrast-enhanced CT"),
    ("CT_GTVpNCCT", "head-neck cancer in non-contrast CT"),
    ("CT_COVID-19-20-CT-SegChallenge", "COVID-19 lung infection in CT"),
    ("CT_COVID19-CT-Seg-Bench", "COVID-19 lung infection in CT"),
    ("MR_QIN-PROSTATE-Lesion", "prostate lesion in MRI"),
    ("MR_WMH", "white matter hyperintensity in MRI"),
    ("MR_ISLES2022", "stroke lesion in MRI"),
    ("MR_BraTS-T1c", "brain tumor in post-contrast T1 MRI"),
    ("MR_BraTS-T1n", "brain tumor in native T1 MRI"),
    ("MR_BraTS-T2f", "brain tumor in T2 FLAIR MRI"),
    ("MR_BraTS-T2w", "brain tumor in T2 weighted MRI"),
    ("MR_Head", "head or brain tumor in MRI"),
    ("PET_autoPET", "FDG-avid lesion in PET"),
]


def stable_float(text: str) -> float:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def infer_dataset_and_prompt(path: Path):
    text = str(path)
    for dataset, prompt in DATASET_RULES:
        if dataset in text:
            return dataset, prompt
    return None, None


def split_for_file(path: Path, val_ratio: float, test_ratio: float):
    r = stable_float(path.name)
    if r < test_ratio:
        return "test"
    if r < test_ratio + val_ratio:
        return "val"
    return "train"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", default=str(DEFAULT_TRAIN_ROOT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    train_root = Path(args.train_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(train_root.rglob("*.npz")):
        dataset, prompt = infer_dataset_and_prompt(path)
        if dataset is None:
            continue
        rel = path.relative_to(WORKSPACE)
        rows.append(
            {
                "file": str(rel),
                "dataset": dataset,
                "prompt": prompt,
                "split": split_for_file(path, args.val_ratio, args.test_ratio),
            }
        )

    manifest = out_dir / "tumor_finetune_manifest.tsv"
    with manifest.open("w", encoding="utf-8") as f:
        f.write("file\tdataset\tprompt\tsplit\n")
        for row in rows:
            f.write(f"{row['file']}\t{row['dataset']}\t{row['prompt']}\t{row['split']}\n")

    counts = {}
    for row in rows:
        key = (row["dataset"], row["split"])
        counts[key] = counts.get(key, 0) + 1

    summary = [
        {"dataset": dataset, "split": split, "n": n}
        for (dataset, split), n in sorted(counts.items())
    ]
    with (out_dir / "tumor_finetune_manifest_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"total": len(rows), "summary": summary}, f, indent=2, ensure_ascii=False)

    print(json.dumps({"total": len(rows), "manifest": str(manifest)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
