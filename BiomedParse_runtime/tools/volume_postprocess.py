from __future__ import annotations

import numpy as np
from scipy import ndimage
import torch


def filter_small_components_3d(mask: torch.Tensor, min_component_voxels: int) -> torch.Tensor:
    if min_component_voxels <= 1:
        return mask

    binary_mask = mask > 0
    if not torch.any(binary_mask):
        return mask

    mask_np = binary_mask.detach().cpu().numpy().astype(np.uint8)
    structure = ndimage.generate_binary_structure(rank=3, connectivity=1)
    labeled, num_components = ndimage.label(mask_np, structure=structure)
    if num_components == 0:
        return torch.zeros_like(mask)

    component_sizes = np.bincount(labeled.ravel())
    keep_ids = np.flatnonzero(component_sizes >= min_component_voxels)
    keep_ids = keep_ids[keep_ids != 0]
    if keep_ids.size == 0:
        return torch.zeros_like(mask)

    kept_np = np.isin(labeled, keep_ids)
    kept = torch.from_numpy(kept_np).to(mask.device)
    return kept.to(mask.dtype)


def smooth_slice_area_jumps(mask: torch.Tensor, max_area_ratio: float = 4.0) -> torch.Tensor:
    if max_area_ratio <= 1.0:
        return mask

    binary_mask = mask > 0
    if binary_mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {tuple(binary_mask.shape)}")

    areas = binary_mask.reshape(binary_mask.shape[0], -1).sum(dim=1)
    smoothed = binary_mask.clone()

    for idx in range(1, binary_mask.shape[0] - 1):
        prev_area = int(areas[idx - 1].item())
        curr_area = int(areas[idx].item())
        next_area = int(areas[idx + 1].item())

        if curr_area == 0:
            continue

        neighbor_max = max(prev_area, next_area)
        neighbor_min = min(prev_area, next_area)

        if neighbor_max == 0 and curr_area > 0:
            smoothed[idx] = False
            continue

        if neighbor_min > 0 and curr_area > int(max_area_ratio * neighbor_max):
            overlap = smoothed[idx] & (smoothed[idx - 1] | smoothed[idx + 1])
            smoothed[idx] = overlap
            continue

        if neighbor_max > 0 and curr_area < int(neighbor_min / max_area_ratio):
            smoothed[idx] = smoothed[idx] | (smoothed[idx - 1] & smoothed[idx + 1])

    return smoothed.to(mask.dtype)


def refine_volume_masks(
    mask_preds: torch.Tensor,
    *,
    min_component_voxels: int = 64,
    max_area_ratio: float = 4.0,
) -> torch.Tensor:
    if mask_preds.ndim != 4:
        raise ValueError(f"Expected mask_preds with shape [N, D, H, W], got {tuple(mask_preds.shape)}")

    refined = mask_preds.clone()
    for idx in range(refined.shape[0]):
        binary_mask = (refined[idx] > 0.5).to(torch.uint8)
        binary_mask = filter_small_components_3d(binary_mask, min_component_voxels=min_component_voxels)
        binary_mask = smooth_slice_area_jumps(binary_mask, max_area_ratio=max_area_ratio)
        refined[idx] = binary_mask.to(refined.dtype)

    return refined
