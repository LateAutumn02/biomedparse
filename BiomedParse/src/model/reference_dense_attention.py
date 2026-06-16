"""Dense query-reference attention for masked visual examples."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ReferenceDenseAttention(nn.Module):
    """Fuse masked reference tokens into a query feature map.

    The output projection is zero initialized, so attaching this module leaves
    the pretrained BiomedParse prediction unchanged before adaptation.
    """

    def __init__(
        self,
        in_channels: int = 1536,
        hidden_dim: int = 256,
        num_heads: int = 8,
        grid_size: int = 4,
        dropout: float = 0.0,
        use_gate: bool = False,
        gate_init: float = -6.0,
        output_init_std: float = 0.0,
        feature_ratio: float = 0.0,
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.grid_size = int(grid_size)
        self.use_gate = bool(use_gate)
        self.feature_ratio = float(feature_ratio)
        self.query_projection = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
        self.reference_projection = nn.Conv2d(
            in_channels, hidden_dim, kernel_size=1
        )
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.reference_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output_projection = nn.Conv2d(
            hidden_dim, in_channels, kernel_size=1
        )
        if self.use_gate:
            self.gate_logit = nn.Parameter(torch.tensor(float(gate_init)))
            self.gate_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter("gate_logit", None)
            self.register_parameter("gate_scale", None)
        if output_init_std > 0:
            nn.init.normal_(
                self.output_projection.weight, mean=0.0, std=output_init_std
            )
        else:
            nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def _reference_tokens(
        self,
        reference_feature: torch.Tensor,
        reference_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = F.interpolate(
            reference_mask.float(),
            size=reference_feature.shape[-2:],
            mode="nearest",
        )
        projected = self.reference_projection(reference_feature)
        masked = projected * mask

        global_sum = masked.flatten(2).sum(dim=-1)
        global_count = mask.flatten(2).sum(dim=-1).clamp_min(1.0)
        global_token = global_sum / global_count

        grid_sum = F.adaptive_avg_pool2d(
            masked, (self.grid_size, self.grid_size)
        )
        grid_count = F.adaptive_avg_pool2d(
            mask, (self.grid_size, self.grid_size)
        ).clamp_min(1e-6)
        grid_tokens = (grid_sum / grid_count).flatten(2).transpose(1, 2)

        tokens = torch.cat((global_token.unsqueeze(1), grid_tokens), dim=1)
        return self.reference_norm(tokens)

    def forward(
        self,
        query_feature: torch.Tensor,
        reference_feature: torch.Tensor,
        reference_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query_feature.shape[0] != reference_feature.shape[0]:
            raise ValueError(
                "Query and reference feature batches must have equal size"
            )
        query = self.query_projection(query_feature)
        batch, channels, height, width = query.shape
        query_tokens = query.flatten(2).transpose(1, 2)
        query_tokens = self.query_norm(query_tokens)
        reference_tokens = self._reference_tokens(
            reference_feature, reference_mask
        )
        query_global = self.query_norm(query_tokens.mean(dim=1))
        reference_global = reference_tokens[:, 0]
        similarity = F.cosine_similarity(
            query_global, reference_global, dim=-1
        )
        attended, attention_weights = self.cross_attention(
            query_tokens,
            reference_tokens,
            reference_tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        attended = attended.transpose(1, 2).reshape(
            batch, channels, height, width
        )
        residual = self.output_projection(attended)
        if self.feature_ratio > 0:
            query_rms = query_feature.float().square().mean(
                dim=(1, 2, 3), keepdim=True
            ).sqrt()
            residual_rms = residual.float().square().mean(
                dim=(1, 2, 3), keepdim=True
            ).sqrt().clamp_min(1e-6)
            # The scale is calibration, not a trainable normalization path.
            # Detaching it avoids exploding gradients when the freshly
            # initialized output projection has very small RMS.
            scale = (query_rms / residual_rms).clamp(max=100.0).detach()
            residual = residual * scale.to(residual.dtype) * self.feature_ratio
        if self.gate_logit is not None:
            gate = (
                self.gate_logit + self.gate_scale * similarity
            ).sigmoid()
            residual = residual * gate[:, None, None, None]
        fused = query_feature + residual
        return fused, attention_weights, similarity
