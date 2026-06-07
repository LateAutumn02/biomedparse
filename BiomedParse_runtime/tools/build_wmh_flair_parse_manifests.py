"""Build focused BiomedParse train/eval manifests for WMH FLAIR."""

from __future__ import annotations

import csv
import json
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
TRAIN_DIR = WORKSPACE / "dataset/3D_train_npz_all/MRI/MR_WMH_FLAIR"
BASELINE_RESULTS = WORKSPACE / "BiomedParse_runtime/eval_outputs/full_survey/results.jsonl"
OUT_DIR = WORKSPACE / "BiomedParse_runtime/eval_outputs/tumor_f1_research/wmh_flair_parse"
PROMPT = "Detection of white matter hyperintensities within cerebral FLAIR magnetic resonance"


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = [
        {
            "file": str(path.relative_to(WORKSPACE)),
            "dataset": "MR_WMH_FLAIR",
            "prompt": PROMPT,
            "split": "train",
        }
        for path in sorted(TRAIN_DIR.glob("*.npz"))
    ]
    write_tsv(
        OUT_DIR / "train_manifest.tsv",
        ["file", "dataset", "prompt", "split"],
        train_rows,
    )

    # The focused experiment intentionally does not mix T1 or unrelated
    # preserve samples, because the previous experiment measured negative
    # transfer from T1 into FLAIR.
    write_tsv(
        OUT_DIR / "preserve_manifest.tsv",
        ["file", "dataset", "prompt", "split"],
        [],
    )

    eval_rows = []
    with BASELINE_RESULTS.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not row["file"].startswith("MR_WMH_FLAIR_"):
                continue
            eval_rows.append(
                {
                    "file": row["file"],
                    "dataset": "MR_WMH_FLAIR",
                    "name": "white matter hyperintensity",
                    "F1": row["F1"],
                    "DSC_TP": row["DSC_TP"],
                    "prompt": PROMPT,
                }
            )
    write_tsv(
        OUT_DIR / "eval_targets.tsv",
        ["file", "dataset", "name", "F1", "DSC_TP", "prompt"],
        eval_rows,
    )

    summary = {
        "train_cases": len(train_rows),
        "eval_cases": len(eval_rows),
        "prompt": PROMPT,
    }
    with (OUT_DIR / "manifest_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
