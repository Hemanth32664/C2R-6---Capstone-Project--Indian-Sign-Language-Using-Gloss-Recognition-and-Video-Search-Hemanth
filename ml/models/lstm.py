"""Model A: bidirectional LSTM over landmark sequences (the simple deep baseline)."""
from __future__ import annotations

import torch
from torch import nn

from ml import config


class LandmarkLSTM(nn.Module):
    name = "lstm"

    def __init__(self, n_classes: int, input_dim: int = config.FEATURE_DIM, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.embed_dim = 2 * hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.embed_dim, n_classes))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, 2*hidden] (mean over time of the BiLSTM outputs)."""
        out, _ = self.lstm(self.input_norm(x))
        return out.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))
