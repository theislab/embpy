"""Optional PyTorch fusion; importing these estimators does not import torch."""

from .multimodal import EarlyFusion, LateFusion

__all__ = ["EarlyFusion", "LateFusion"]
