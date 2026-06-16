"""Evaluate all manifest tasks while loading the BiomedParse model only once."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from eval_reference_dense_attention_3d import (
    WORKSPACE,
    checkpoint_model_options,
    evaluate_case,
    load_fusion_checkpoint,
)
from reference_vector_index import SliceVectorIndex
from train_reference_dense_attention_brats import build_model


def summarize(rows):
    summary = {}
    for condition in ("text_only", "correct_reference", "wrong_reference"):
        selected = [row for row in rows if row["condition"] == condition]
        summary[condition] = {
            "dice": float(np.mean([row["dice"] for row in selected])),
            "lesion_f1": float(np.mean([row["lesion_f1"] for row in selected])),
            "cases": len(selected),
        }
    summary["reference_gain"] = {
        "dice": summary["correct_reference"]["dice"] - summary["text_only"]["dice"],
        "lesion_f1": (
            summary["correct_reference"]["lesion_f1"]
            - summary["text_only"]["lesion_f1"]
        ),
        "correct_minus_wrong_dice": (
            summary["correct_reference"]["dice"]
            - summary["wrong_reference"]["dice"]
        ),
        "correct_minus_wrong_f1": (
            summary["correct_reference"]["lesion_f1"]
            - summary["wrong_reference"]["lesion_f1"]
        ),
    }
    return summary


def select_dataset_cases(tasks, limit):
    """Pick a shared case subset per dataset that covers the most target labels."""
    if limit <= 0:
        return {}
    grouped = defaultdict(list)
    for task in tasks:
        grouped[task["validation_dataset"]].append(task)
    selected = {}
    for dataset, dataset_tasks in grouped.items():
        file_tasks = defaultdict(set)
        for task_index, task in enumerate(dataset_tasks):
            for filename in task["files"]:
                file_tasks[filename].add(task_index)
        uncovered = set(range(len(dataset_tasks)))
        chosen = []
        while file_tasks and len(chosen) < limit:
            filename = max(
                file_tasks,
                key=lambda item: (
                    len(file_tasks[item] & uncovered),
                    len(file_tasks[item]),
                    item,
                ),
            )
            chosen.append(filename)
            uncovered -= file_tasks.pop(filename)
        selected[dataset] = set(chosen)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--inference-batch-size", type=int, default=8)
    parser.add_argument("--max-cases-per-dataset", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected_cases = select_dataset_cases(
        manifest["tasks"], args.max_cases_per_dataset
    )
    device = torch.device(args.device)
    model = build_model(
        WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt",
        256,
        8,
        4,
        **checkpoint_model_options(args.checkpoint),
    )
    load_fusion_checkpoint(model, args.checkpoint)
    model.eval().to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_cache = {}
    all_summaries = []

    for task_number, task in enumerate(manifest["tasks"], start=1):
        task_id = task["task_id"]
        output = args.output_dir / f"{task_id}.jsonl"
        summary_path = output.with_suffix(".summary.json")
        if summary_path.exists():
            all_summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue
        index_dir = task["index_dir"]
        index = index_cache.setdefault(index_dir, SliceVectorIndex(index_dir))
        profile = {
            "class_id": task["validation_class_id"],
            "val_class_id": task["validation_class_id"],
            "reference_class_id": task["reference_class_id"],
            "wrong_class_id": task["wrong_reference_class_id"],
        }
        task_files = task["files"]
        if selected_cases:
            task_files = [
                filename
                for filename in task_files
                if filename in selected_cases[task["validation_dataset"]]
            ]
        rows = []
        for case_number, filename in enumerate(task_files, start=1):
            image_path = WORKSPACE / "dataset/3D_val_npz" / filename
            gt_path = WORKSPACE / "dataset/3D_val_gt/3D_val_gt_text" / filename
            if not image_path.exists() or not gt_path.exists():
                continue
            rows.extend(
                evaluate_case(
                    model,
                    index,
                    image_path,
                    gt_path,
                    profile,
                    args.image_size,
                    args.threshold,
                    device,
                    args.inference_batch_size,
                )
            )
            with output.open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {
                        "task": task_number,
                        "tasks": len(manifest["tasks"]),
                        "task_id": task_id,
                        "case": case_number,
                        "cases": len(task_files),
                    }
                ),
                flush=True,
            )
        if not rows:
            continue
        summary = {
            "task": task,
            "metrics": summarize(rows),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        all_summaries.append(summary)
        (args.output_dir / "summary.json").write_text(
            json.dumps(all_summaries, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
