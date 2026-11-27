"""Build a recognition model by name."""
from __future__ import annotations

MODEL_NAMES = ("logreg", "lstm", "transformer", "rgb", "fusion")


def build_model(name: str, n_classes: int, **kwargs):
    if name == "logreg":
        from ml.models.sklearn_baseline import PooledLogReg
        return PooledLogReg(**kwargs)
    if name == "lstm":
        from ml.models.lstm import LandmarkLSTM
        return LandmarkLSTM(n_classes, **kwargs)
    if name == "transformer":
        from ml.models.transformer import PoseTransformer
        return PoseTransformer(n_classes, **kwargs)
    if name == "rgb":
        from ml.models.fusion import FusionTransformer
        return FusionTransformer(n_classes, use_pose=False, use_rgb=True, **kwargs)
    if name == "fusion":
        from ml.models.fusion import FusionTransformer
        return FusionTransformer(n_classes, use_pose=True, use_rgb=True, **kwargs)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
