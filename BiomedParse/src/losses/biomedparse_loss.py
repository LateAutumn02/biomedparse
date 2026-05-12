import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

# Assuming MedSamLoss and DiceLoss classes are imported or defined above


class ExistenceMarginLoss(nn.Module):
    """Margin-based existence loss: requires pos logit > m, neg logit < -m.

    Unlike BCE which penalises all errors equally, margin loss only activates
    when the existence score falls within the margin. This focuses the model
    on slices where detection is genuinely ambiguous rather than well-separated.
    """

    def __init__(self, margin: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.margin = float(margin)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [N, D], targets: [N, D] binary
        pos = targets * torch.relu(self.margin - logits)
        neg = (1.0 - targets) * torch.relu(self.margin + logits)
        loss = pos + neg

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class LesionSizeCalibratedLoss(nn.Module):
    """Per-pixel BCE weighted by inverse lesion component size.

    Small lesions get higher per-pixel weight so they aren't drowned out
    by large lesions during training.
    """

    def __init__(self, alpha: float = 1.0, min_weight: float = 0.1, reduction: str = "mean"):
        super().__init__()
        self.alpha = float(alpha)
        self.min_weight = float(min_weight)
        self.reduction = reduction

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor,
        component_weights: torch.Tensor,
    ) -> torch.Tensor:
        # pred: [N, 1, H, W], target: [N, 1, H, W], component_weights: [N, 1, H, W]
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        weight = 1.0 / (component_weights.clamp_min(1.0)).pow(self.alpha)
        weight = weight.clamp_min(self.min_weight)
        loss = bce * weight

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class SliceTransitionEntropyLoss(nn.Module):
    """Penalise large prediction-entropy changes between adjacent slices.

    Encourages the model to produce smoothly-varying predictions along z.
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred_logits: torch.Tensor) -> torch.Tensor:
        # pred_logits: [N, D, H, W]
        probs = pred_logits.sigmoid()
        entropy = -(probs * probs.clamp_min(1e-8).log() +
                    (1 - probs) * (1 - probs).clamp_min(1e-8).log())  # [N, D, H, W]
        slice_entropy = entropy.mean(dim=(-1, -2))  # [N, D]
        delta = (slice_entropy[:, 1:] - slice_entropy[:, :-1]).abs()  # [N, D-1]

        if self.reduction == "mean":
            return delta.mean()
        if self.reduction == "sum":
            return delta.sum()
        return delta


class StudentTLoss2D(nn.Module):
    """A lightweight 2D Student-t robust loss adapted from the public t-loss repo."""

    def __init__(self, nu: float = 1.0, epsilon: float = 1e-6, reduction: str = "none"):
        super().__init__()
        self.nu = float(nu)
        self.epsilon = float(epsilon)
        self.reduction = reduction

    def forward(self, input_tensor: torch.Tensor, target_tensor: torch.Tensor) -> torch.Tensor:
        if input_tensor.shape != target_tensor.shape:
            raise ValueError(f"Expected matching shapes, got {tuple(input_tensor.shape)} and {tuple(target_tensor.shape)}")
        if input_tensor.ndim != 4:
            raise ValueError(f"Expected [N, 1, H, W], got {tuple(input_tensor.shape)}")

        delta_sq = (input_tensor - target_tensor).pow(2).flatten(1).sum(dim=1)
        dim = float(input_tensor.shape[-2] * input_tensor.shape[-1])
        nu = max(self.nu, self.epsilon)
        # Normalize by spatial dimensionality so the robust term can be mixed with BCE
        # without overwhelming the original segmentation objective.
        loss = 0.5 * (nu + dim) * torch.log1p(delta_sq / nu) / dim

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {self.reduction}")

class BaseAnchoredExistenceLoss(nn.Module):
    """Penalise existence-logit drift from the frozen base model during fine-tuning.

    The base model has strong, well-calibrated detection. Fine-tuning can silently
    erode that signal, which manifests as F1 degradation. This loss acts as a
    soft anchor: it penalises the fine-tuned model when its existence logits stray
    too far from the base model, weighted by how confident the base model is.

        L_anchor = w(x) * || e_ft - e_base ||_2^2
        w(x)     = sigmoid(k * (|e_base| - c))

    The confidence weight ensures that the anchor is tightest where the base model
    is most certain, and looser where the base model is already ambivalent.
    """

    def __init__(self, k: float = 2.0, c: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.k = float(k)
        self.c = float(c)
        self.reduction = reduction

    def forward(
        self,
        existence_logits: torch.Tensor,
        base_existence_logits: torch.Tensor,
    ) -> torch.Tensor:
        # existence_logits:      [N, D]  fine-tuned model
        # base_existence_logits: [N, D]  frozen base model
        diff_sq = (existence_logits - base_existence_logits).pow(2)
        weight = torch.sigmoid(self.k * (base_existence_logits.abs() - self.c))
        loss = weight * diff_sq

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {self.reduction}")


class BaseAnchoredAreaLoss(nn.Module):
    """Penalise per-slice mask-area drift from the frozen base model.

    Mask area is a compact detection proxy: a drop in predicted area (especially
    on positive slices) signals eroding detection confidence. Anchoring area is
    much cheaper than anchoring full per-pixel logits while still capturing the
    key detection-preservation signal.

        L_area = |area_ft - area_base| / max(area_base, eps)
    """

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        self.eps = float(eps)
        self.reduction = reduction

    def forward(
        self,
        pred_logits: torch.Tensor,   # [N, D, H, W]  fine-tuned logits
        base_area: torch.Tensor,     # [N, D]  pre-computed base sigmoid area per slice
    ) -> torch.Tensor:
        pred_area = pred_logits.sigmoid().mean(dim=(-1, -2))  # [N, D]
        relative_error = (pred_area - base_area).abs() / base_area.clamp_min(self.eps)

        if self.reduction == "mean":
            return relative_error.mean()
        if self.reduction == "sum":
            return relative_error.sum()
        if self.reduction == "none":
            return relative_error
        raise ValueError(f"Unsupported reduction: {self.reduction}")


class ParetoDetectionRiskLoss(nn.Module):
    """Pareto-aware detection risk penalty for tumor-aware fine-tuning.

    Penalises excessive detection degradation by adding a hinge penalty when the
    probabilistic risk of misdetection exceeds a tolerance threshold.

        FN_risk  = y * sigma(-s)       # P(false negative) for positive slices
        FP_risk  = (1-y) * sigma(s)    # P(false positive) for negative slices
        R_detect = FN_risk + FP_risk
        L_pareto = max(0, R_detect - tau)^2

    The hinge design tolerates small detection errors (below tau) while
    quadratically penalising risk above the threshold, allowing the model to
    focus on segmentation quality as long as detection does not degrade too much.
    """

    def __init__(self, tau: float = 0.1, reduction: str = "mean"):
        super().__init__()
        if not 0.0 < tau < 1.0:
            raise ValueError(f"tau must be in (0, 1), got {tau}")
        self.tau = float(tau)
        self.reduction = reduction

    def forward(self, existence_logits: torch.Tensor, existence_target: torch.Tensor) -> torch.Tensor:
        # existence_logits: [N, D]  raw logits before sigmoid
        # existence_target: [N, D]  binary {0, 1}
        probs = existence_logits.sigmoid()
        fn_risk = existence_target * (1.0 - probs)
        fp_risk = (1.0 - existence_target) * probs
        r_detect = fn_risk + fp_risk
        penalty = torch.relu(r_detect - self.tau).pow(2)

        if self.reduction == "mean":
            return penalty.mean()
        if self.reduction == "sum":
            return penalty.sum()
        if self.reduction == "none":
            return penalty
        raise ValueError(f"Unsupported reduction: {self.reduction}")


def batch_edge_masks(masks: torch.Tensor) -> torch.Tensor:
    # masks: [B,1,H,W]
    x = masks.float()                         # [B,1,H,W]
    x = F.pad(x, (1,1,1,1), mode='replicate')    # [B,1,H+2,W+2]
    dil = F.max_pool2d(x, 3, stride=1)           # [B,1,H,W]
    ero = -F.max_pool2d(-x, 3, stride=1)         # [B,1,H,W]
    grad = dil - ero
    return (1*(grad>0)).float()  # [B,1,H,W]
class HungarianMatcher(nn.Module):
    def __init__(self):
        super(HungarianMatcher, self).__init__()

    def forward(self, pred_masks, target_masks):
        batch_size, num_queries, height, width = pred_masks.shape
        pred_masks_flat = pred_masks.view(
            batch_size, num_queries, -1
        )  # Flatten height and width
        target_masks_flat = target_masks.view(
            batch_size, -1
        ).float()  # Flatten height and width and convert to float

        matched_pred_indices = []
        matched_target_indices = []

        for i in range(batch_size):
            pred_flat = pred_masks_flat[i]
            target_flat = target_masks_flat[i]

            # Calculate pairwise cost
            cost_matrix = torch.cdist(pred_flat, target_flat.unsqueeze(0), p=2).squeeze(
                0
            )

            # Hungarian matching
            row_ind, col_ind = linear_sum_assignment(cost_matrix.detach().cpu().numpy())
            matched_pred_indices.append(torch.tensor(row_ind, device=pred_masks.device))
            matched_target_indices.append(
                torch.tensor(col_ind, device=target_masks.device)
            )

        return matched_pred_indices, matched_target_indices


class SEEMLoss(nn.Module):
    def __init__(self, matcher=None, loss=None):
        super(SEEMLoss, self).__init__()
        self.matcher = matcher if matcher else HungarianMatcher()
        self.loss = loss if loss else torch.nn.CrossEntropyLoss()

    def forward(self, predictions, labels):

        # temperature = predictions["logit_scale"]
        # # pred_masks = predictions["pred_masks"]
        target_masks = labels

        # matched_pred_indices, matched_target_indices = self.matcher(
        #     pred_masks, target_masks
        # )

        # batch_size = len(matched_pred_indices)

        batch_size, num_masks, height, width = predictions.shape
        mask_pred_results = []
        for idx in range(batch_size):
            pred_gmasks = predictions[idx]
            if height != target_masks.shape[-2] or width != target_masks.shape[-1]:
                pred_gmasks = torch.nn.functional.interpolate(
                    pred_gmasks[None,],
                    size=target_masks.shape[-2:],
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )[0]
            # v_emb = predictions["pred_gtexts"][idx]
            # t_emb = predictions["class_emb"][idx]

            # # v1 similarity
            # t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-7)
            # v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)

            # logits = torch.matmul(v_emb, t_emb.t())
            # out_prob = temperature.exp().clamp(max=100) * logits
            # matched_id = out_prob.max(0)[1]
            # matched_mask = pred_gmasks[matched_id, :, :][None, :, :]
            mask_pred_results.append(pred_gmasks)

            # losses = []
            # for i in range(batch_size):
            #     pred_indices = matched_pred_indices[i]
            #     # print(pred_indices)
            #     target_indices = matched_target_indices[i]

            #     selected_pred_masks = pred_masks[i, pred_indices]
            #     selected_target_masks = target_masks[i, target_indices]

            #     # cross entropy between logits and selected target masks
            #     pred_gmasks = predictions["pred_gmasks"][i]
            #     v_emb = predictions["pred_gtexts"][i]
            #     t_emb = predictions["class_emb"][i]

            #     t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-7)
            #     v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)

            #     logits = torch.matmul(v_emb, t_emb.t())  # [101]
            #     logits = logits.unsqueeze(0)

            #     ce = torch.nn.CrossEntropyLoss()
            #     ce_loss = ce(logits, pred_indices)

            # Register a hook on the tensors only if they require gradients
            # if selected_pred_masks.requires_grad:
            #     selected_pred_masks.register_hook(
            #         lambda grad: print(f"Grad of selected_pred_masks: {grad}")
            #     )

            # Note: We do not register a hook on `selected_target_masks` because it typically does not require gradients

            # loss = self.loss(selected_pred_masks, selected_target_masks) + ce_loss
            # losses.append(loss)
        mask_preds = torch.stack(mask_pred_results, dim=0)
        total_loss = self.loss(mask_preds, target_masks)

        # # Register a hook on the total loss
        # if total_loss.requires_grad:
        #     total_loss.register_hook(lambda grad: print(f"Grad of total_loss: {grad}"))

        return total_loss

import time
class BiomedParseLossCLS(nn.Module):
    # SEEM loss with classification for object detection
    def __init__(self, matcher=None, loss=None, cls_coeff=1.0, pos_weight=3.0, edge_coeff=0.0):
        super(BiomedParseLossCLS, self).__init__()
        self.matcher = matcher if matcher else HungarianMatcher()
        self.loss_fn = loss if loss else torch.nn.CrossEntropyLoss(reduction="none")
        self.cls_loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_weight))
        self.cls_coeff = cls_coeff
        self.edge_coeff = edge_coeff

    def forward(self, predictions, labels):

        batch_size, num_masks, height, width = labels.shape
        labels = labels.view(batch_size * num_masks, 1, height, width)
        target_masks = (1*(labels > 0)).float()  # [B*N,1,H,W]
        pred_gmasks = predictions["pred_gmasks"]
        if pred_gmasks.shape[-2:] != (height, width):
            pred_gmasks = F.interpolate(
                pred_gmasks,
                size=(height, width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        existence_target = (target_masks.flatten(1).sum(dim=1) > 0).float()  # [B*N]
        seg_loss = self.loss_fn(pred_gmasks, target_masks)
        cls_loss = self.cls_loss_fn(
            predictions["object_existence"].view(batch_size * num_masks),
            existence_target,
        )
        
        if self.edge_coeff > 0:
            edge_masks = predictions["edge_masks"]
            if edge_masks.shape[-2:] != (height, width):
                edge_masks = F.interpolate(edge_masks, size=(height, width), mode="bicubic", align_corners=False, antialias=True)
            target_edges = batch_edge_masks(labels)
            edge_loss = self.loss_fn(edge_masks.float(), target_edges.float())
            
        total_loss = self.cls_coeff * cls_loss + seg_loss * existence_target \
            + self.edge_coeff * edge_loss * existence_target
        return total_loss.mean()
        
        # for idx in range(batch_size * num_masks):
        #     if target_masks[idx].sum() == 0:
        #         # classificaiton loss with 0 
        #         total_loss += self.cls_loss(
        #             predictions["object_existence"][idx], 
        #             torch.tensor([0.0], device=predictions["object_existence"].device))
        #     else:
        #         total_loss += self.loss(pred_gmasks[idx], target_masks[idx])
        #         total_loss += self.cls_loss(
        #             predictions["object_existence"][idx], 
        #             torch.tensor([1.0], device=predictions["object_existence"].device))
        # print("SEEMLossCLS time: ", time.time()-t0)
        # return total_loss / num_masks / batch_size


class BiomedParseLoss3DCLSConsistency(nn.Module):
    def __init__(
        self,
        matcher=None,
        loss=None,
        cls_coeff=1.0,
        pos_weight=3.0,
        consistency_coeff=0.2,
        robust_loss=None,
        robust_loss_coeff=0.0,
        robust_positive_only=True,
        pareto_loss=None,
        pareto_coeff=0.0,
        base_anchor_loss=None,
        base_anchor_coeff=0.0,
        base_anchor_area_loss=None,
        base_anchor_area_coeff=0.0,
        existence_margin_loss=None,
        existence_margin_coeff=0.0,
        entropy_transition_loss=None,
        entropy_transition_coeff=0.0,
    ):
        super().__init__()
        self.matcher = matcher if matcher else HungarianMatcher()
        self.loss_fn = loss if loss else torch.nn.BCEWithLogitsLoss(reduction="none")
        self.cls_loss_fn = torch.nn.BCEWithLogitsLoss(
            reduction="none", pos_weight=torch.tensor(pos_weight)
        )
        self.transition_loss_fn = torch.nn.SmoothL1Loss(reduction="none")
        self.cls_coeff = cls_coeff
        self.consistency_coeff = consistency_coeff
        self.robust_loss = robust_loss
        self.robust_loss_coeff = robust_loss_coeff
        self.robust_positive_only = robust_positive_only
        self.pareto_loss = pareto_loss
        self.pareto_coeff = pareto_coeff
        self.base_anchor_loss = base_anchor_loss
        self.base_anchor_coeff = base_anchor_coeff
        self.base_anchor_area_loss = base_anchor_area_loss
        self.base_anchor_area_coeff = base_anchor_area_coeff
        self.existence_margin_loss = existence_margin_loss
        self.existence_margin_coeff = existence_margin_coeff
        self.entropy_transition_loss = entropy_transition_loss
        self.entropy_transition_coeff = entropy_transition_coeff

    def forward(self, predictions, labels, slice_weights=None,
                base_existence_logits=None, base_pred_gmasks=None):
        if labels.ndim == 4:
            labels = labels.unsqueeze(1)
        if labels.ndim != 5:
            raise ValueError(f"Expected labels shape [B, P, D, H, W] or [B, D, H, W], got {tuple(labels.shape)}")

        pred_gmasks = predictions["pred_gmasks"]
        if pred_gmasks.ndim != 5:
            raise ValueError(f"Expected pred_gmasks shape [B, P, D, H, W], got {tuple(pred_gmasks.shape)}")

        batch_size, num_masks, depth, height, width = labels.shape
        target_masks = (labels > 0).float()

        pred_flat = pred_gmasks.reshape(batch_size * num_masks, 1, depth, pred_gmasks.shape[-2], pred_gmasks.shape[-1])
        target_flat = target_masks.reshape(batch_size * num_masks, 1, depth, height, width)
        if pred_flat.shape[-2:] != (height, width):
            pred_flat = F.interpolate(
                pred_flat,
                size=(depth, height, width),
                mode="trilinear",
                align_corners=False,
            )

        seg_loss = self.loss_fn(pred_flat, target_flat)
        seg_loss = seg_loss.mean(dim=(1, 3, 4))

        existence_target = (target_flat.flatten(3).sum(dim=3) > 0).float().squeeze(1)
        cls_loss = self.cls_loss_fn(
            predictions["object_existence"].reshape(batch_size * num_masks, depth),
            existence_target,
        )

        if slice_weights is not None:
            if slice_weights.ndim == 2:
                slice_weights = slice_weights.unsqueeze(1)
            if slice_weights.ndim != 3:
                raise ValueError(f"Expected slice_weights shape [B, P, D] or [B, D], got {tuple(slice_weights.shape)}")
            if slice_weights.shape != (batch_size, num_masks, depth):
                raise ValueError(
                    f"Expected slice_weights shape {(batch_size, num_masks, depth)}, got {tuple(slice_weights.shape)}"
                )
            flat_slice_weights = slice_weights.reshape(batch_size * num_masks, depth).to(seg_loss.device, dtype=seg_loss.dtype)
            seg_loss = (seg_loss * flat_slice_weights).sum(dim=1) / flat_slice_weights.sum(dim=1).clamp_min(1e-6)
            cls_loss = (cls_loss * flat_slice_weights).sum(dim=1) / flat_slice_weights.sum(dim=1).clamp_min(1e-6)
        else:
            seg_loss = seg_loss.mean(dim=1)
            cls_loss = cls_loss.mean(dim=1)

        total_loss = seg_loss + self.cls_coeff * cls_loss

        if self.robust_loss is not None and self.robust_loss_coeff > 0:
            robust_input = pred_flat.sigmoid().transpose(1, 2).reshape(batch_size * num_masks * depth, 1, height, width)
            robust_target = target_flat.transpose(1, 2).reshape(batch_size * num_masks * depth, 1, height, width)
            robust_loss = self.robust_loss(robust_input, robust_target).reshape(batch_size * num_masks, depth)
            robust_mask = existence_target if self.robust_positive_only else torch.ones_like(existence_target)
            if slice_weights is not None:
                robust_weight = flat_slice_weights * robust_mask
                robust_loss = (robust_loss * robust_weight).sum(dim=1) / robust_weight.sum(dim=1).clamp_min(1.0)
            else:
                robust_loss = (robust_loss * robust_mask).sum(dim=1) / robust_mask.sum(dim=1).clamp_min(1.0)
            total_loss = total_loss + self.robust_loss_coeff * robust_loss

        if self.pareto_loss is not None and self.pareto_coeff > 0:
            pareto_penalty = self.pareto_loss(
                predictions["object_existence"].reshape(batch_size * num_masks, depth),
                existence_target,
            )
            total_loss = total_loss + self.pareto_coeff * pareto_penalty

        if self.base_anchor_loss is not None and self.base_anchor_coeff > 0 and base_existence_logits is not None:
            anchor_penalty = self.base_anchor_loss(
                predictions["object_existence"].reshape(batch_size * num_masks, depth),
                base_existence_logits.reshape(batch_size * num_masks, depth).to(
                    dtype=predictions["object_existence"].dtype,
                    device=predictions["object_existence"].device,
                ),
            )
            total_loss = total_loss + self.base_anchor_coeff * anchor_penalty

        if self.base_anchor_area_loss is not None and self.base_anchor_area_coeff > 0 and base_pred_gmasks is not None:
            pred_logits_2d = pred_flat.squeeze(1)  # [B*P, D, H, W]
            base_area = base_pred_gmasks.to(dtype=pred_logits_2d.dtype, device=pred_logits_2d.device)
            area_penalty = self.base_anchor_area_loss(pred_logits_2d, base_area)
            total_loss = total_loss + self.base_anchor_area_coeff * area_penalty

        if self.existence_margin_loss is not None and self.existence_margin_coeff > 0:
            margin_penalty = self.existence_margin_loss(
                predictions["object_existence"].reshape(batch_size * num_masks, depth),
                existence_target,
            )
            total_loss = total_loss + self.existence_margin_coeff * margin_penalty

        if self.entropy_transition_loss is not None and self.entropy_transition_coeff > 0 and depth > 1:
            entropy_loss = self.entropy_transition_loss(
                pred_flat.sigmoid().squeeze(1)  # [B*P, D, H, W]
            )
            total_loss = total_loss + self.entropy_transition_coeff * entropy_loss

        if self.consistency_coeff > 0 and depth > 1:
            probs = pred_flat.sigmoid().mean(dim=(-1, -2))
            target_area = target_flat.mean(dim=(-1, -2))
            pred_delta = probs[:, :, 1:] - probs[:, :, :-1]
            target_delta = target_area[:, :, 1:] - target_area[:, :, :-1]
            pair_weight = ((existence_target[:, 1:] + existence_target[:, :-1]) > 0).float()
            transition_loss = self.transition_loss_fn(pred_delta, target_delta).squeeze(1)
            transition_loss = (transition_loss * pair_weight).sum(dim=1) / pair_weight.sum(dim=1).clamp_min(1.0)
            total_loss = total_loss + self.consistency_coeff * transition_loss

        return total_loss.mean()
