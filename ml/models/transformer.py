"""Model B: Pose Transformer encoder with a [CLS] token (main recognition model)."""
from __future__ import annotations

import torch
from torch import nn

from ml import config


class PoseTransformer(nn.Module):
    name = "transformer"

    def __init__(self, n_classes: int, input_dim: int = config.FEATURE_DIM, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 4, dropout: float = 0.2, max_len: int = 256):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.embed_dim = d_model
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, d_model] ([CLS] output)."""
        B, T, _ = x.shape
        if T + 1 > self.pos.shape[1]:
            raise ValueError(f"Sequence length {T} exceeds max_len {self.pos.shape[1] - 1}")
        h = self.proj(x)
        h = torch.cat([self.cls.expand(B, -1, -1), h], dim=1) + self.pos[:, : T + 1]
        h = self.encoder(h)
        return self.norm(h[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))
