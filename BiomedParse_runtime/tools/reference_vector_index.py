"""BiomedParse slice embeddings and exact cosine reference retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def labels_to_words(labels: np.ndarray, num_words: int = 4) -> np.ndarray:
    words = np.zeros(num_words, dtype=np.uint64)
    for label in np.unique(labels):
        label = int(label)
        if label <= 0 or label >= num_words * 64:
            continue
        words[label // 64] |= np.uint64(1) << np.uint64(label % 64)
    return words


class SliceVectorIndex:
    """Memory-mapped vectors with structured metadata.

    Vectors are L2-normalized during index construction, so inner product is
    cosine similarity. Metadata filtering happens before the matrix product.
    """

    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        with (self.index_dir / "manifest.json").open("r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.vectors = np.load(self.index_dir / "vectors.npy", mmap_mode="r")
        self.file_ids = np.load(self.index_dir / "file_ids.npy", mmap_mode="r")
        self.slice_ids = np.load(self.index_dir / "slice_ids.npy", mmap_mode="r")
        self.label_words = np.load(
            self.index_dir / "label_words.npy", mmap_mode="r"
        )
        with (self.index_dir / "files.json").open("r", encoding="utf-8") as f:
            self.files = json.load(f)
        groups_path = self.index_dir / "file_groups.json"
        if groups_path.exists():
            with groups_path.open("r", encoding="utf-8") as f:
                self.file_groups = json.load(f)
        else:
            self.file_groups = self.files
        text_vectors_path = self.index_dir / "text_vectors.npy"
        prompts_path = self.index_dir / "prompts.json"
        if text_vectors_path.exists() and prompts_path.exists():
            self.text_vectors = np.load(text_vectors_path, mmap_mode="r")
            with prompts_path.open("r", encoding="utf-8") as f:
                prompt_rows = json.load(f)
            self.prompt_class_ids = np.asarray(
                [row["class_id"] for row in prompt_rows], dtype=np.int32
            )
            self.prompts = [row["prompt"] for row in prompt_rows]
        else:
            self.text_vectors = None
            self.prompt_class_ids = np.empty(0, dtype=np.int32)
            self.prompts = []

    def __len__(self):
        return int(self.vectors.shape[0])

    def vector_for(self, file_path: str | Path, slice_id: int) -> np.ndarray:
        file_path = str(Path(file_path).resolve())
        try:
            file_id = self.files.index(file_path)
        except ValueError as exc:
            raise KeyError(f"File is not indexed: {file_path}") from exc
        matches = np.flatnonzero(
            (self.file_ids == file_id) & (self.slice_ids == int(slice_id))
        )
        if len(matches) != 1:
            raise KeyError(
                f"Expected one vector for {file_path} slice {slice_id}, got {len(matches)}"
            )
        return np.asarray(self.vectors[int(matches[0])], dtype=np.float32)

    def text_vector_for_class(self, class_id: int) -> np.ndarray:
        if self.text_vectors is None:
            raise RuntimeError(f"Index has no text vectors: {self.index_dir}")
        matches = np.flatnonzero(self.prompt_class_ids == int(class_id))
        if len(matches) != 1:
            raise KeyError(f"Expected one prompt for class {class_id}, got {len(matches)}")
        return np.asarray(self.text_vectors[int(matches[0])], dtype=np.float32)

    def _candidate_mask(
        self,
        exclude_file: str | Path | None,
        exclude_group: str | None,
    ) -> np.ndarray:
        candidate = np.ones(len(self), dtype=bool)
        if exclude_file is not None:
            exclude_file = str(Path(exclude_file).resolve())
            if exclude_file in self.files:
                query_file_id = self.files.index(exclude_file)
                candidate &= self.file_ids != query_file_id
                if exclude_group is None:
                    exclude_group = self.file_groups[query_file_id]
        if exclude_group is not None:
            excluded_ids = np.array(
                [
                    file_id
                    for file_id, group in enumerate(self.file_groups)
                    if group == exclude_group
                ],
                dtype=np.int32,
            )
            if len(excluded_ids):
                candidate &= ~np.isin(self.file_ids, excluded_ids)
        return candidate

    def search_joint(
        self,
        query_vector: np.ndarray,
        query_text_vector: np.ndarray,
        exclude_file: str | Path | None = None,
        exclude_group: str | None = None,
        top_k: int = 5,
        visual_weight: float = 0.7,
    ) -> list[dict]:
        """Rank (slice, prompt) pairs using visual and text cosine scores."""
        if self.text_vectors is None:
            raise RuntimeError(
                f"Index has no text vectors. Attach a prompt map to {self.index_dir}"
            )
        if not 0.0 <= visual_weight <= 1.0:
            raise ValueError("visual_weight must be between 0 and 1")

        query = np.asarray(query_vector, dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        query_text = np.asarray(query_text_vector, dtype=np.float32)
        query_text /= max(float(np.linalg.norm(query_text)), 1e-12)

        base_candidate = self._candidate_mask(exclude_file, exclude_group)
        base_rows = np.flatnonzero(base_candidate)
        if len(base_rows) == 0:
            return []
        visual_scores = np.clip(
            np.asarray(self.vectors[base_rows], dtype=np.float32) @ query,
            -1.0,
            1.0,
        )
        text_scores = np.clip(
            np.asarray(self.text_vectors, dtype=np.float32) @ query_text,
            -1.0,
            1.0,
        )

        pair_rows = []
        pair_prompt_ids = []
        pair_visual_scores = []
        pair_text_scores = []
        for prompt_id, class_id in enumerate(self.prompt_class_ids):
            word = int(class_id) // 64
            bit = np.uint64(1) << np.uint64(int(class_id) % 64)
            has_label = (self.label_words[base_rows, word] & bit) != 0
            count = int(has_label.sum())
            if count == 0:
                continue
            pair_rows.append(base_rows[has_label])
            pair_prompt_ids.append(np.full(count, prompt_id, dtype=np.int32))
            pair_visual_scores.append(visual_scores[has_label])
            pair_text_scores.append(
                np.full(count, text_scores[prompt_id], dtype=np.float32)
            )
        if not pair_rows:
            return []

        rows = np.concatenate(pair_rows)
        prompt_ids = np.concatenate(pair_prompt_ids)
        visual = np.concatenate(pair_visual_scores)
        text = np.concatenate(pair_text_scores)
        scores = visual_weight * visual + (1.0 - visual_weight) * text
        keep = min(int(top_k), len(rows))
        selected = np.argpartition(scores, -keep)[-keep:]
        selected = selected[np.argsort(scores[selected])[::-1]]

        results = []
        for pair_id in selected:
            row_id = int(rows[pair_id])
            prompt_id = int(prompt_ids[pair_id])
            file_id = int(self.file_ids[row_id])
            results.append(
                {
                    "score": float(scores[pair_id]),
                    "visual_score": float(visual[pair_id]),
                    "text_score": float(text[pair_id]),
                    "file": self.files[file_id],
                    "slice_id": int(self.slice_ids[row_id]),
                    "row_id": row_id,
                    "class_id": int(self.prompt_class_ids[prompt_id]),
                    "prompt": self.prompts[prompt_id],
                }
            )
        return results

    def search(
        self,
        query_vector: np.ndarray,
        class_id: int,
        exclude_file: str | Path | None = None,
        exclude_group: str | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        class_id = int(class_id)
        if class_id <= 0 or class_id >= self.label_words.shape[1] * 64:
            raise ValueError(f"class_id {class_id} is outside the indexed label range")

        word = class_id // 64
        bit = np.uint64(1) << np.uint64(class_id % 64)
        candidate = (self.label_words[:, word] & bit) != 0
        candidate &= self._candidate_mask(exclude_file, exclude_group)

        candidate_ids = np.flatnonzero(candidate)
        if len(candidate_ids) == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        scores = np.asarray(
            self.vectors[candidate_ids], dtype=np.float32
        ) @ query

        keep = min(int(top_k), len(candidate_ids))
        local_ids = np.argpartition(scores, -keep)[-keep:]
        local_ids = local_ids[np.argsort(scores[local_ids])[::-1]]

        results = []
        for local_id in local_ids:
            row_id = int(candidate_ids[int(local_id)])
            file_id = int(self.file_ids[row_id])
            results.append(
                {
                    "score": float(scores[int(local_id)]),
                    "file": self.files[file_id],
                    "slice_id": int(self.slice_ids[row_id]),
                    "row_id": row_id,
                }
            )
        return results
