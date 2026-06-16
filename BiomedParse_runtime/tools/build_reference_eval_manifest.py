"""Build low-Dice validation tasks that have a compatible compact reference index."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from reference_vector_index import SliceVectorIndex


WORKSPACE = Path(__file__).resolve().parents[2]
SURVEY = WORKSPACE / "BiomedParse_runtime/eval_outputs/per_label_survey/per_case_label.jsonl"
PROMPTS = WORKSPACE / "dataset/CVPR25_TextSegFMData_with_class.json"
INDEX_ROOT = WORKSPACE / "BiomedParse_runtime/reference_indices_compact"
TRAIN_CONFIG = (
    WORKSPACE
    / "BiomedParse_runtime/train_outputs/reference_full_finetune_20260614/ratio_025/config.json"
)
OUTPUT = (
    WORKSPACE
    / "BiomedParse_runtime/eval_outputs/reference_full_finetune_20260614/eval_manifest_low_dice.json"
)


DATASET_ALIASES = {
    "CT_TotalSeg": [
        "CT_TotalSeg_organs",
        "CT_TotalSeg_cardiac",
        "CT_TotalSeg_muscles",
    ],
    "CT_totalseg-vertebrae": ["CT_TotalSeg-vertebrae"],
    "CT_TCIA-LCTSC": ["CT_ThoracicOrgans-TCIA-LCTSC"],
    "MR_AMOSMR": ["MR_AMOS"],
    "MR_heart-ACDC": ["MR_Heart_ACDC"],
    "MR_crossmoda": ["MR_T1c_crossMoDA_Tumor_Cochlea"],
    "MR_totalseg": ["MR_TotalSeg"],
    "US_Low-limb-Leg15": ["US_Low-limb-Leg"],
    "US_Low-limb-Leg16": ["US_Low-limb-Leg"],
    "US_Low-limb-Leg40": ["US_Low-limb-Leg"],
}


def index_key(index_root: Path, dataset: str) -> str | None:
    matches = sorted(index_root.glob(f"*__{dataset}"))
    return matches[0].name if len(matches) == 1 else None


def normalized(text: str) -> str:
    text = str(text).lower().replace("-", " ")
    text = re.sub(
        r"\b(ct|mr|mri|imaging|image|scan|scans|whole body|abdomen|abdominal|"
        r"head and neck|showing|visualization|delineation|segmentation|observed|"
        r"anatomy|structures?|region|detected|identification|localization|based)\b",
        " ",
        text,
    )
    return " ".join(re.findall(r"[a-z0-9]+", text))


def prompt_score(validation_prompts: list[str], reference_prompts: list[str]) -> float:
    scores = []
    for validation in validation_prompts:
        left = normalized(validation)
        for reference in reference_prompts:
            right = normalized(reference)
            if not left or not right:
                continue
            if left in right or right in left:
                scores.append(min(len(left), len(right)) / max(len(left), len(right)))
            scores.append(SequenceMatcher(None, left, right).ratio())
    return max(scores, default=0.0)


def slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return value[:64] or "target"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-dice", type=float, default=0.85)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    prompt_map = json.loads(PROMPTS.read_text(encoding="utf-8"))
    config = json.loads(TRAIN_CONFIG.read_text(encoding="utf-8"))
    trained = set(config["datasets"])
    groups = defaultdict(list)
    with SURVEY.open("r", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            groups[(row["dataset"], int(row["label_id"]), row["name"])].append(row)

    tasks, skipped = [], []
    for (val_dataset, val_class_id, name), rows in sorted(groups.items()):
        mean_dice = sum(float(row["dice"]) for row in rows) / len(rows)
        if mean_dice > args.max_dice:
            continue
        candidates = DATASET_ALIASES.get(val_dataset, [val_dataset])
        candidates = [dataset for dataset in candidates if dataset in trained]
        validation_prompts = sorted({row["prompt"] for row in rows})
        scored = []
        for dataset in candidates:
            for class_text, values in prompt_map.get(dataset, {}).items():
                if not class_text.isdigit() or not isinstance(values, list) or not values:
                    continue
                scored.append(
                    (
                        prompt_score(validation_prompts, values),
                        dataset,
                        int(class_text),
                        values[0],
                    )
                )
        scored.sort(reverse=True)
        best = scored[0] if scored else None
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        if (
            best is None
            or best[0] < 0.45
            or (best[0] < 0.99 and best[0] - second_score < 0.03)
        ):
            skipped.append(
                {
                    "validation_dataset": val_dataset,
                    "validation_class_id": val_class_id,
                    "name": name,
                    "mean_dice": mean_dice,
                    "reason": f"ambiguous prompt match: {scored[:3]}",
                }
            )
            continue
        match_score, reference_dataset, reference_class_id, reference_name = best
        key = index_key(INDEX_ROOT, reference_dataset)
        if key is None:
            skipped.append(
                {
                    "validation_dataset": val_dataset,
                    "validation_class_id": val_class_id,
                    "name": name,
                    "mean_dice": mean_dice,
                    "reason": f"compact index not found for {reference_dataset}",
                }
            )
            continue
        index = SliceVectorIndex(INDEX_ROOT / key)
        present = []
        for class_text in prompt_map[reference_dataset]:
            if not class_text.isdigit():
                continue
            class_id = int(class_text)
            word, bit_id = divmod(class_id, 64)
            bit = np.uint64(1) << np.uint64(bit_id)
            if ((index.label_words[:, word] & bit) != 0).any():
                present.append(class_id)
        wrong = next((class_id for class_id in present if class_id != reference_class_id), None)
        wrong = 0 if wrong is None else wrong
        tasks.append(
            {
                "task_id": (
                    f"{val_dataset}__label_{val_class_id}__{slug(name)}"
                    f"__ref_{reference_dataset}_{reference_class_id}"
                ),
                "validation_dataset": val_dataset,
                "validation_class_id": val_class_id,
                "name": name,
                "mean_survey_dice": mean_dice,
                "files": sorted({row["file"] for row in rows}),
                "reference_dataset": reference_dataset,
                "reference_class_id": reference_class_id,
                "reference_name": reference_name,
                "prompt_match_score": match_score,
                "wrong_reference_class_id": wrong,
                "index_dir": str(INDEX_ROOT / key),
            }
        )

    payload = {
        "max_survey_dice": args.max_dice,
        "num_tasks": len(tasks),
        "num_validation_datasets": len({task["validation_dataset"] for task in tasks}),
        "tasks": tasks,
        "skipped": skipped,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("num_tasks", "num_validation_datasets")}))
    print(f"skipped={len(skipped)} output={args.output}")


if __name__ == "__main__":
    main()
