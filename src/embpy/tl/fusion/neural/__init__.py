"""Optional PyTorch fusion; importing these estimators does not import torch."""

from .concat import ConcatMLPFusion
from .deepsets import DeepSetsFusion
from .gated import GatedFusion
from .multimodal import LateFusion

__all__ = ["ConcatMLPFusion", "DeepSetsFusion", "GatedFusion", "LateFusion"]
