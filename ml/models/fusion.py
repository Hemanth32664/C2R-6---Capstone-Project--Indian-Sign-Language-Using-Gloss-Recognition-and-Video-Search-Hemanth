"""Model D: RGB + pose fusion.

RGB frames are first turned into per-frame visual features with a frozen pretrained CNN
(scripts/extract_rgb_features.py, ResNet-18 -> 512-d per frame). This model fuses them with the
pose features frame by frame and runs a temporal Transformer.

Model C (RGB-only) is this same class with use_pose=False, so the ablation
pose-only (Model B) vs RGB-only (C) vs fusion (D) uses identical training code.
Whether fusion actually helps must be shown experimentally on your data.
"""
from __future__ import annotations

import torch
from torch import nn

from ml import config


class FusionTransformer(nn.Module):
    name = "fusion"

    def __init__(self, n_classes: int, rgb_dim: int = 512, pose_dim: int = config.FEATURE_DIM,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 4, dropout: float = 0.2,
                 use_pose: bool = True, use_rgb: bool = True, max_len: int = 256):
        super().__init__()
        if not (use_pose or use_rgb):
            raise ValueError("At least one modality must be enabled")
        self.use_pose, self.use_rgb, self.pose_dim = use_pose, use_rgb, pose_dim
        if use_pose:
            self.pose_proj = nn.Sequential(nn.LayerNorm(pose_dim), nn.Linear(pose_dim, d_model))
        if use_rgb:
            self.rgb_proj = nn.Sequential(nn.LayerNorm(rgb_dim), nn.Linear(rgb_dim, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.embed_dim = d_model
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, pose_dim + rgb_dim] (pose features first, then RGB features)."""
        pose, rgb = x[..., : self.pose_dim], x[..., self.pose_dim:]
        h = 0
        if self.use_pose:
            h = h + self.pose_proj(pose)
        if self.use_rgb:
            h = h + self.rgb_proj(rgb)
        B, T, _ = h.shape
        h = torch.cat([self.cls.expand(B, -1, -1), h], dim=1) + self.pos[:, : T + 1]
        return self.norm(self.encoder(h)[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))
