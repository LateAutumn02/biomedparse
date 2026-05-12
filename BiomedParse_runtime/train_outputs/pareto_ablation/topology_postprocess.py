"""Topology-aware sparse lesion energy post-processing (Math Idea 5).

Takes a probability volume and refines it using topological constraints:
  - Small-component removal (suppresses noise fragments)
  - Z-axis hole filling (enforces inter-slice continuity)
  - Size-aware thresholding (lower threshold for small lesions)

These operations are applied in sequence and do not require retraining.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def topology_refine(
    probability: np.ndarray,
    *,
    threshold: float = 0.5,
    min_component_voxels: int = 50,
    min_component_slices: int = 2,
    z_fill_max_gap: int = 1,
    z_fill_overlap_ratio: float = 0.1,
    small_lesion_threshold: float | None = None,
    small_lesion_max_slices: int = 4,
    small_lesion_max_area_ratio: float = 0.01,
    connectivity: int = 3,
) -> np.ndarray:
    """Refine a probability volume using topology constraints.

    Args:
        probability: [D, H, W] float array in [0, 1].
        threshold: base binarisation threshold.
        min_component_voxels: remove 3D connected components smaller than this.
        min_component_slices: remove components spanning fewer than this many z-slices.
        z_fill_max_gap: maximum z-gap (in slices) to fill for a single component.
        z_fill_overlap_ratio: minimum slice-to-slice IoU to consider a component
            continuous across slices when filling gaps.
        small_lesion_threshold: lower threshold for small lesions (None disables).
        small_lesion_max_slices: components spanning ≤ this many slices are "small".
        small_lesion_max_area_ratio: mean slice area / total image area ≤ this ratio.
        connectivity: 1=4-connectivity(2D), 2=8-connectivity(2D), 3=26-connectivity(3D).

    Returns:
        binary [D, H, W] uint8 array.
    """
    prob = np.asarray(probability, dtype=np.float32)
    if prob.ndim == 2:
        prob = prob[np.newaxis, :, :]  # [H, W] -> [1, H, W]
    if prob.ndim != 3:
        raise ValueError(f"Expected 3D [D, H, W] input, got shape {prob.shape}")

    depth, height, width = prob.shape

    # --- step 1: base threshold ---
    binary = (prob >= threshold).astype(np.uint8)

    # --- step 2: connected-component filtering ---
    if min_component_voxels > 0 or min_component_slices > 1 or small_lesion_threshold is not None:
        if connectivity == 3:
            structure = ndimage.generate_binary_structure(3, 3)  # 26-connectivity
        elif connectivity == 2:
            # 8-connectivity per slice, no z-connection
            structure = np.zeros((3, 3, 3), dtype=bool)
            structure[1] = ndimage.generate_binary_structure(2, 2)
        else:
            structure = None  # scipy default

        labeled, num_features = ndimage.label(binary, structure=structure)
        if num_features > 0:
            for label_id in range(1, num_features + 1):
                component_mask = labeled == label_id
                voxel_count = int(component_mask.sum())

                # Z-span
                z_slices = np.any(component_mask, axis=(1, 2))
                z_count = int(z_slices.sum())

                # Per-slice mean area
                if z_count > 0:
                    slice_areas = component_mask.sum(axis=(1, 2))
                    mean_area = slice_areas[z_slices].mean()
                else:
                    mean_area = 0.0

                # Small-lesion re-threshold
                if (
                    small_lesion_threshold is not None
                    and z_count <= small_lesion_max_slices
                    and mean_area / (height * width) <= small_lesion_max_area_ratio
                ):
                    # Use a lower threshold for this small component
                    component_prob = prob[component_mask]
                    if component_prob.max() >= small_lesion_threshold:
                        new_mask = (prob >= small_lesion_threshold) & (
                            ndimage.binary_dilation(component_mask, iterations=2)
                        )
                        binary = binary | new_mask

                # Remove if too small
                if voxel_count < min_component_voxels or (min_component_slices > 1 and z_count < min_component_slices):
                    binary[labeled == label_id] = 0

    # --- step 3: z-axis hole filling ---
    if z_fill_max_gap > 0:
        binary = _fill_z_gaps(
            binary,
            max_gap=z_fill_max_gap,
            overlap_ratio=z_fill_overlap_ratio,
        )

    return binary


def _fill_z_gaps(
    binary: np.ndarray,
    max_gap: int,
    overlap_ratio: float,
) -> np.ndarray:
    """Fill z-axis gaps in 3D binary masks.

    If a connected component (tracked by slice-to-slice overlap) exists on
    slices z-gap-1 and z, and intermediate slices are empty, fill them.
    """
    depth = binary.shape[0]
    if depth < 3:
        return binary

    result = binary.copy()

    # Label connected components on each slice independently
    per_slice_labels = []
    for z in range(depth):
        lbl, n = ndimage.label(result[z], structure=ndimage.generate_binary_structure(2, 2))
        per_slice_labels.append((lbl, n))

    # Track component lineage across slices by overlap
    # For each slice, components that overlap significantly with components
    # in the previous filled slice are considered the same "lesion".
    for gap in range(1, max_gap + 1):
        for z in range(depth - gap - 1):
            z_prev = z
            z_next = z + gap + 1

            prev_mask = result[z_prev] > 0
            next_mask = result[z_next] > 0

            if not prev_mask.any() or not next_mask.any():
                continue

            lbl_prev, n_prev = per_slice_labels[z_prev]
            lbl_next, n_next = per_slice_labels[z_next]

            # Check each pair of components that overlap across the gap
            prev_components = set(np.unique(lbl_prev[prev_mask])) - {0}
            next_components = set(np.unique(lbl_next[next_mask])) - {0}

            for pl in prev_components:
                pm = lbl_prev == pl
                for nl in next_components:
                    nm = lbl_next == nl
                    intersection = pm & nm
                    if not intersection.any():
                        continue
                    union = pm | nm
                    iou = intersection.sum() / max(union.sum(), 1)
                    if iou >= overlap_ratio:
                        # Fill intermediate slices
                        for fill_z in range(z_prev + 1, z_next):
                            result[fill_z] = np.maximum(result[fill_z], pm.astype(np.uint8))

    return result
