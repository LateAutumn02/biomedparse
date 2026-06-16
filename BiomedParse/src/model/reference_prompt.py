"""Reference-image prompt encoder for few-shot BiomedParse adaptation."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.GELU(),
        )


class ReferencePromptEncoder(nn.Module):
    """Encode a masked reference image and fuse it into frozen text tokens.

    The reference branch is intentionally independent from the query backbone.
    This keeps the original BiomedParse image and language encoders frozen while
    allowing a small support-image pathway to learn dataset-specific appearance.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        encoder_width: int = 64,
        token_grid_size: int = 4,
        nheads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.token_grid_size = int(token_grid_size)

        self.encoder = nn.Sequential(
            ConvNormAct(4, encoder_width, stride=2),
            ConvNormAct(encoder_width, encoder_width * 2, stride=2),
            ConvNormAct(encoder_width * 2, encoder_width * 4, stride=2),
            ConvNormAct(encoder_width * 4, hidden_dim, stride=2),
        )
        self.mask_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.reference_norm = nn.LayerNorm(hidden_dim)
        self.text_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=nheads,
            dropout=dropout,
            batch_first=False,
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _prepare_image(image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError(
                f"reference_image must be [B, C, H, W], got {tuple(image.shape)}"
            )
        image = image.float()
        if image.shape[1] == 1:
            image = image.expand(-1, 3, -1, -1)
        elif image.shape[1] != 3:
            raise ValueError(
                f"reference_image must have 1 or 3 channels, got {image.shape[1]}"
            )
        if image.detach().amax() > 1.5:
            image = image / 255.0
        return image

    @staticmethod
    def _prepare_mask(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim != 4 or mask.shape[1] != 1:
            raise ValueError(
                f"reference_mask must be [B, 1, H, W], got {tuple(mask.shape)}"
            )
        mask = (mask.float() > 0).float()
        if mask.shape[-2:] != size:
            mask = F.interpolate(mask, size=size, mode="nearest")
        return mask

    def encode_reference(
        self,
        reference_image: torch.Tensor,
        reference_mask: torch.Tensor,
    ) -> torch.Tensor:
        image = self._prepare_image(reference_image)
        mask = self._prepare_mask(reference_mask, image.shape[-2:])

        features = self.encoder(torch.cat([image * mask, mask], dim=1))
        grid = F.adaptive_avg_pool2d(
            features, (self.token_grid_size, self.token_grid_size)
        )
        grid_tokens = grid.flatten(2).permute(2, 0, 1)

        feature_mask = F.interpolate(mask, size=features.shape[-2:], mode="nearest")
        weighted = (features * feature_mask).flatten(2).sum(dim=-1)
        area = feature_mask.flatten(2).sum(dim=-1).clamp_min(1.0)
        masked_token = self.mask_projection(weighted / area).unsqueeze(0)

        return self.reference_norm(torch.cat([masked_token, grid_tokens], dim=0))

    def forward(
        self,
        text_tokens: torch.Tensor,
        reference_image: torch.Tensor,
        reference_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if text_tokens.ndim != 3:
            raise ValueError(
                f"text_tokens must be [L, B, C], got {tuple(text_tokens.shape)}"
            )

        reference_tokens = self.encode_reference(reference_image, reference_mask)
        if reference_tokens.shape[1] != text_tokens.shape[1]:
            if reference_tokens.shape[1] == 1:
                reference_tokens = reference_tokens.expand(
                    -1, text_tokens.shape[1], -1
                )
            else:
                raise ValueError(
                    "Reference and text batch sizes differ: "
                    f"{reference_tokens.shape[1]} vs {text_tokens.shape[1]}"
                )

        normalized_text = self.text_norm(text_tokens)
        attended, _ = self.cross_attention(
            query=normalized_text,
            key=reference_tokens,
            value=reference_tokens,
            need_weights=False,
        )
        pooled_reference = reference_tokens.mean(dim=0, keepdim=True).expand_as(
            normalized_text
        )
        gate = self.fusion_gate(
            torch.cat([normalized_text, pooled_reference], dim=-1)
        )
        fused = text_tokens + gate * self.output_projection(attended)
        return fused, reference_tokens

