"""PyTorch model tests (skipped when torch is not installed): pytest -q tests/test_torch_models.py"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ml import config  # noqa: E402
from ml.models.factory import build_model  # noqa: E402


@pytest.mark.parametrize("name,extra", [("lstm", 0), ("transformer", 0), ("rgb", 512), ("fusion", 512)])
def test_forward_and_embed_shapes(name, extra):
    model = build_model(name, n_classes=7)
    x = torch.randn(3, config.NUM_FRAMES, config.FEATURE_DIM + extra)
    assert model(x).shape == (3, 7)
    assert model.embed(x).shape == (3, model.embed_dim)


def test_transformer_learns_a_toy_problem():
    """A few optimisation steps on two easily separable classes must reduce the loss."""
    torch.manual_seed(0)
    model = build_model("transformer", n_classes=2, n_layers=2)
    x = torch.randn(32, config.NUM_FRAMES, config.FEATURE_DIM)
    y = torch.tensor([0, 1] * 16)
    x[y == 1] += 1.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = None
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first * 0.5
