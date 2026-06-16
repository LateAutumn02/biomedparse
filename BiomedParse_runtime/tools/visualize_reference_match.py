"""Visualize one query slice and its joint image/text reference match."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "BiomedParse_runtime/tools"))

from reference_vector_index import SliceVectorIndex  # noqa: E402


DEFAULT_INDEX = (
    WORKSPACE / "BiomedParse_runtime/reference_indices/MRI__MR_Heart_ACDC"
)
DEFAULT_OUTPUT = (
    WORKSPACE / "BiomedParse_runtime/eval_outputs/reference_match_acdc"
)


def overlay(ax, image: np.ndarray, mask: np.ndarray, title: str, color):
    ax.imshow(image, cmap="gray")
    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    rgba[..., :3] = color
    rgba[..., 3] = mask.astype(np.float32) * 0.45
    ax.imshow(rgba)
    ax.contour(mask, levels=[0.5], colors=[color], linewidths=1.5)
    ax.set_title(title)
    ax.axis("off")


def crop_to_content(image: np.ndarray, mask: np.ndarray, margin: int = 24):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return image, mask
    y0 = max(0, int(rows.min()) - margin)
    y1 = min(image.shape[0], int(rows.max()) + margin + 1)
    x0 = max(0, int(cols.min()) - margin)
    x1 = min(image.shape[1], int(cols.max()) + margin + 1)
    return image[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX))
    parser.add_argument("--query-contains", default="patient033_frame01")
    parser.add_argument("--query-slice", type=int, default=5)
    parser.add_argument("--class-id", type=int, default=2)
    parser.add_argument("--visual-weight", type=float, default=0.7)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    index = SliceVectorIndex(args.index_dir)
    matches = [path for path in index.files if args.query_contains in path]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one query matching {args.query_contains}, got {len(matches)}"
        )
    query_file = matches[0]
    query_vector = index.vector_for(query_file, args.query_slice)
    query_text = index.text_vector_for_class(args.class_id)
    results = index.search_joint(
        query_vector,
        query_text,
        exclude_file=query_file,
        top_k=1,
        visual_weight=args.visual_weight,
    )
    if not results:
        raise RuntimeError("No reference match found")
    result = results[0]

    with np.load(query_file) as data:
        query_image = data["imgs"][args.query_slice]
        query_mask = data["gts"][args.query_slice] == args.class_id
    with np.load(result["file"]) as data:
        reference_image = data["imgs"][result["slice_id"]]
        reference_mask = data["gts"][result["slice_id"]] == result["class_id"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "query_file": query_file,
        "query_slice": args.query_slice,
        "query_class_id": args.class_id,
        "query_prompt": index.prompts[
            int(np.flatnonzero(index.prompt_class_ids == args.class_id)[0])
        ],
        **result,
    }
    with (output_dir / "match.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    overlay(
        axes[0],
        query_image,
        query_mask,
        f"Query\n{Path(query_file).stem}, slice {args.query_slice}",
        (0.2, 1.0, 0.2),
    )
    overlay(
        axes[1],
        reference_image,
        reference_mask,
        f"Top-1 reference\n{Path(result['file']).stem}, slice {result['slice_id']}",
        (0.1, 0.7, 1.0),
    )
    fig.suptitle(
        f"Prompt: {result['prompt']} | visual={result['visual_score']:.4f}, "
        f"text={result['text_score']:.4f}, joint={result['score']:.4f}"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "query_reference_match.png", dpi=180)
    plt.close(fig)

    query_crop, query_mask_crop = crop_to_content(query_image, query_mask)
    ref_crop, ref_mask_crop = crop_to_content(reference_image, reference_mask)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    overlay(axes[0], query_crop, query_mask_crop, "Query crop + GT", (0.2, 1.0, 0.2))
    overlay(axes[1], ref_crop, ref_mask_crop, "Reference crop + GT", (0.1, 0.7, 1.0))
    fig.suptitle(f"Joint retrieval score: {result['score']:.4f}")
    fig.tight_layout()
    fig.savefig(output_dir / "query_reference_match_crops.png", dpi=180)
    plt.close(fig)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
