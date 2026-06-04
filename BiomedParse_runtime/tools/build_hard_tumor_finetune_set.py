"""Map low-F1 validation tumor failures to matching training data.

This builds a focused fine-tuning set instead of training on all tumor data:

- hard_train: training samples from datasets that have low F1 in validation
- preserve_train: high-DSC_TP categories used to prevent boundary Dice collapse
- val_targets: low-F1 validation cases used only for evaluation
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_TUMOR_CASES = WORKSPACE / "BiomedParse_runtime/eval_outputs/per_label_survey/per_case_tumor.jsonl"
DEFAULT_TRAIN_MANIFEST = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_finetune_manifest.tsv"
DEFAULT_OUT_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research"


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_tsv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        yield from reader


def write_tsv(path: Path, rows, columns):
    with path.open("w", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tumor-cases", default=str(DEFAULT_TUMOR_CASES))
    parser.add_argument("--train-manifest", default=str(DEFAULT_TRAIN_MANIFEST))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--low-f1", type=float, default=0.5)
    parser.add_argument("--preserve-dsc", type=float, default=0.75)
    parser.add_argument("--max-hard-per-dataset", type=int, default=800)
    parser.add_argument("--max-preserve-per-dataset", type=int, default=120)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tumor_rows = list(read_jsonl(Path(args.tumor_cases)))
    train_rows = list(read_tsv(Path(args.train_manifest)))

    low_rows = [r for r in tumor_rows if float(r["F1"]) < args.low_f1]
    preserve_rows = [
        r for r in tumor_rows
        if float(r["F1"]) >= args.low_f1 and float(r["DSC_TP"]) >= args.preserve_dsc
    ]

    low_datasets = {r["dataset"] for r in low_rows}
    preserve_datasets = {r["dataset"] for r in preserve_rows}

    hard_by_dataset = defaultdict(list)
    preserve_by_dataset = defaultdict(list)
    for row in train_rows:
        if row["dataset"] in low_datasets and row["split"] == "train":
            hard_by_dataset[row["dataset"]].append(row)
        if row["dataset"] in preserve_datasets and row["split"] == "train":
            preserve_by_dataset[row["dataset"]].append(row)

    hard_train = []
    for dataset in sorted(hard_by_dataset):
        hard_train.extend(hard_by_dataset[dataset][: args.max_hard_per_dataset])

    preserve_train = []
    for dataset in sorted(preserve_by_dataset):
        preserve_train.extend(preserve_by_dataset[dataset][: args.max_preserve_per_dataset])

    val_targets = [
        {
            "file": r["file"],
            "dataset": r["dataset"],
            "name": r["name"],
            "F1": r["F1"],
            "DSC_TP": r["DSC_TP"],
            "prompt": r["prompt"],
        }
        for r in low_rows
    ]

    columns = ["file", "dataset", "prompt", "split"]
    write_tsv(out_dir / "tumor_hard_train_manifest.tsv", hard_train, columns)
    write_tsv(out_dir / "tumor_preserve_train_manifest.tsv", preserve_train, columns)
    write_tsv(out_dir / "tumor_low_f1_val_targets.tsv", val_targets, ["file", "dataset", "name", "F1", "DSC_TP", "prompt"])

    summary = {
        "low_f1_threshold": args.low_f1,
        "preserve_dsc_threshold": args.preserve_dsc,
        "low_val_cases": len(low_rows),
        "preserve_val_cases": len(preserve_rows),
        "hard_train": len(hard_train),
        "preserve_train": len(preserve_train),
        "low_val_by_dataset": Counter(r["dataset"] for r in low_rows),
        "hard_train_by_dataset": Counter(r["dataset"] for r in hard_train),
        "preserve_train_by_dataset": Counter(r["dataset"] for r in preserve_train),
    }
    serializable = {
        k: (dict(v) if isinstance(v, Counter) else v)
        for k, v in summary.items()
    }
    with (out_dir / "tumor_hard_finetune_summary.json").open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    print(json.dumps(serializable, ensure_ascii=False))


if __name__ == "__main__":
    main()
