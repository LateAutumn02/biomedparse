"""Build a resumable BiomedParse 2.5D slice-vector index.

The frozen FocalNet query encoder embeds each center slice using its previous
and next slices as channels. Res5 global-average-pooled features are L2
normalized and stored as float16. Search uses exact cosine similarity.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
sys.path.insert(0, str(BIO_ROOT))

from reference_vector_index import SliceVectorIndex, labels_to_words  # noqa: E402


DEFAULT_CHECKPOINT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_OUTPUT_ROOT = WORKSPACE / "BiomedParse_runtime/reference_indices"


def build_backbone(checkpoint: Path, device: torch.device):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(BIO_ROOT / "configs/model"),
        job_name="reference_vector_index",
        version_base=None,
    ):
        cfg = compose(config_name="biomedparse_3D")
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    backbone = model.backbone
    backbone.eval()
    backbone.to(device)
    pixel_mean = float(model.pixel_mean.mean())
    pixel_std = float(model.pixel_std.mean())
    del model
    return backbone, pixel_mean, pixel_std


def attach_text_vectors(
    index_dir: Path,
    prompt_map_path: Path,
    checkpoint: Path,
    device: torch.device,
):
    with prompt_map_path.open("r", encoding="utf-8") as f:
        prompt_map = json.load(f)
    prompt_rows = [
        {"class_id": int(class_id), "prompt": str(prompt)}
        for class_id, prompt in sorted(prompt_map.items(), key=lambda item: int(item[0]))
    ]
    if not prompt_rows:
        raise ValueError(f"Prompt map is empty: {prompt_map_path}")

    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(BIO_ROOT / "configs/model"),
        job_name="reference_text_index",
        version_base=None,
    ):
        cfg = compose(config_name="biomedparse_3D")
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    model.eval().to(device)
    prompts = [row["prompt"] for row in prompt_rows]
    with torch.inference_mode():
        encoded = model.sem_seg_head.encode_prompts(prompts, eval=True)
        text_vectors = F.normalize(encoded["class_emb"].float(), dim=1)
    np.save(index_dir / "text_vectors.npy", text_vectors.cpu().numpy().astype(np.float16))
    with (index_dir / "prompts.json").open("w", encoding="utf-8") as f:
        json.dump(prompt_rows, f, ensure_ascii=False, indent=2)

    manifest_path = index_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest.update(
        {
            "text_encoder": "BiomedParse language encoder class_emb",
            "text_vector_dim": int(text_vectors.shape[1]),
            "num_prompts": len(prompt_rows),
            "joint_similarity": "visual/text cosine late fusion",
        }
    )
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                "index_dir": str(index_dir),
                "num_prompts": len(prompt_rows),
                "text_vector_dim": int(text_vectors.shape[1]),
            }
        )
    )


def pack_25d(volume: np.ndarray) -> torch.Tensor:
    volume = torch.from_numpy(volume.astype(np.float32))
    previous = torch.cat([volume[:1], volume[:-1]], dim=0)
    following = torch.cat([volume[1:], volume[-1:]], dim=0)
    return torch.stack([previous, volume, following], dim=1)


def embed_volume(
    backbone,
    volume: np.ndarray,
    image_size: int,
    batch_size: int,
    device: torch.device,
    pixel_mean: float,
    pixel_std: float,
    amp: str,
) -> np.ndarray:
    packed = pack_25d(volume)
    outputs = []
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)

    with torch.inference_mode():
        for start in range(0, len(packed), batch_size):
            batch = packed[start : start + batch_size].to(device)
            batch = F.interpolate(
                batch,
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
            )
            batch = (batch - pixel_mean) / pixel_std
            with torch.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=dtype is not None and device.type == "cuda",
            ):
                features = backbone(batch)["res5"]
                vectors = features.mean(dim=(-1, -2)).float()
                vectors = F.normalize(vectors, dim=1)
            outputs.append(vectors.cpu().numpy().astype(np.float16))
    return np.concatenate(outputs, axis=0)


def dataset_name(dataset_dir: Path) -> str:
    return f"{dataset_dir.parent.name}__{dataset_dir.name}"


def case_group(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"_frame\d+.*$", "", stem, flags=re.IGNORECASE)
    return stem


def build_dataset_index(args, dataset_dir: Path, backbone, normalization, device):
    files = sorted(dataset_dir.glob("*.npz"))
    if args.max_files > 0:
        files = files[: args.max_files]
    if not files:
        return None

    output_dir = Path(args.output_root) / dataset_name(dataset_dir)
    if (output_dir / "manifest.json").exists() and not args.overwrite:
        print(json.dumps({"skip": str(dataset_dir), "reason": "index exists"}))
        return output_dir

    temp_dir = output_dir.with_name(output_dir.name + ".building")
    shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    all_vectors = []
    all_file_ids = []
    all_slice_ids = []
    all_label_words = []
    indexed_files = []
    file_groups = []
    started = time.time()
    pixel_mean, pixel_std = normalization

    for file_id, path in enumerate(files):
        with np.load(path) as data:
            images = data["imgs"]
            labels = data["gts"]
        if args.positive_only:
            keep_slices = np.flatnonzero(
                (labels > 0).reshape(labels.shape[0], -1).any(axis=1)
            )
        else:
            keep_slices = np.arange(len(images))
        if len(keep_slices) == 0:
            continue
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
        vectors = vectors[keep_slices]
        label_words = np.stack(
            [labels_to_words(labels[index]) for index in keep_slices]
        )
        stored_file_id = len(indexed_files)
        all_vectors.append(vectors)
        all_file_ids.append(
            np.full(len(keep_slices), stored_file_id, dtype=np.int32)
        )
        all_slice_ids.append(keep_slices.astype(np.int32))
        all_label_words.append(label_words)
        indexed_files.append(str(path.resolve()))
        file_groups.append(case_group(path))

        if file_id == 0 or (file_id + 1) % args.log_every == 0:
            print(
                json.dumps(
                    {
                        "dataset": str(dataset_dir),
                        "files_done": file_id + 1,
                        "files_total": len(files),
                        "vectors": int(sum(len(x) for x in all_vectors)),
                        "elapsed_sec": round(time.time() - started, 2),
                    }
                ),
                flush=True,
            )

    vectors = np.concatenate(all_vectors, axis=0)
    np.save(temp_dir / "vectors.npy", vectors)
    np.save(temp_dir / "file_ids.npy", np.concatenate(all_file_ids))
    np.save(temp_dir / "slice_ids.npy", np.concatenate(all_slice_ids))
    np.save(temp_dir / "label_words.npy", np.concatenate(all_label_words))
    with (temp_dir / "files.json").open("w", encoding="utf-8") as f:
        json.dump(indexed_files, f, ensure_ascii=False, indent=2)
    with (temp_dir / "file_groups.json").open("w", encoding="utf-8") as f:
        json.dump(file_groups, f, ensure_ascii=False, indent=2)
    with (temp_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_dir": str(dataset_dir.resolve()),
                "encoder": "BiomedParse FocalNet res5 GAP",
                "context": "[previous, center, next]",
                "similarity": "cosine",
                "image_size": args.image_size,
                "vector_dim": int(vectors.shape[1]),
                "vector_dtype": str(vectors.dtype),
                "num_files": len(files),
                "num_vectors": int(vectors.shape[0]),
                "positive_only": bool(args.positive_only),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    shutil.rmtree(output_dir, ignore_errors=True)
    temp_dir.rename(output_dir)
    return output_dir


def query_index(args):
    index = SliceVectorIndex(args.index_dir)
    vector = index.vector_for(args.query_file, args.query_slice)
    if args.joint:
        text_vector = index.text_vector_for_class(args.class_id)
        rows = index.search_joint(
            vector,
            text_vector,
            exclude_file=args.query_file,
            top_k=args.top_k,
            visual_weight=args.visual_weight,
        )
    else:
        rows = index.search(
            vector,
            class_id=args.class_id,
            exclude_file=args.query_file,
            top_k=args.top_k,
        )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build")
    build.add_argument("--dataset-dir", default="")
    build.add_argument(
        "--all-root",
        default="",
        help="Index every modality/dataset directory under this root.",
    )
    build.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    build.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    build.add_argument("--image-size", type=int, default=224)
    build.add_argument("--batch-size", type=int, default=8)
    build.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    build.add_argument("--max-files", type=int, default=0)
    build.add_argument("--log-every", type=int, default=10)
    build.add_argument("--overwrite", action="store_true")
    build.add_argument("--shard-id", type=int, default=0)
    build.add_argument("--num-shards", type=int, default=1)
    build.add_argument(
        "--positive-only",
        action="store_true",
        help="Store only slices containing at least one foreground label.",
    )

    query = subparsers.add_parser("query")
    query.add_argument("--index-dir", required=True)
    query.add_argument("--query-file", required=True)
    query.add_argument("--query-slice", type=int, required=True)
    query.add_argument("--class-id", type=int, required=True)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--joint", action="store_true")
    query.add_argument("--visual-weight", type=float, default=0.7)

    attach_text = subparsers.add_parser("attach-text")
    attach_text.add_argument("--index-dir", required=True)
    attach_text.add_argument("--prompt-map", required=True)
    attach_text.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))

    args = parser.parse_args()
    if args.command == "query":
        query_index(args)
        return
    if args.command == "attach-text":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        attach_text_vectors(
            Path(args.index_dir),
            Path(args.prompt_map),
            Path(args.checkpoint),
            device,
        )
        return

    if not args.dataset_dir and not args.all_root:
        parser.error("build requires --dataset-dir or --all-root")
    if args.dataset_dir and args.all_root:
        parser.error("Use only one of --dataset-dir and --all-root")

    if args.dataset_dir:
        dataset_dirs = [Path(args.dataset_dir)]
    else:
        root = Path(args.all_root)
        dataset_dirs = sorted(
            path
            for modality in root.iterdir()
            if modality.is_dir()
            for path in modality.iterdir()
            if path.is_dir()
        )
        if args.num_shards < 1:
            parser.error("--num-shards must be at least 1")
        if not 0 <= args.shard_id < args.num_shards:
            parser.error("--shard-id must be in [0, num-shards)")
        dataset_dirs = dataset_dirs[args.shard_id :: args.num_shards]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, pixel_mean, pixel_std = build_backbone(
        Path(args.checkpoint), device
    )
    for directory in dataset_dirs:
        build_dataset_index(
            args,
            directory,
            backbone,
            (pixel_mean, pixel_std),
            device,
        )


if __name__ == "__main__":
    main()
