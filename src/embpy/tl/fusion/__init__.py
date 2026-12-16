"""Fusion of multiple representations of the same entities.

``LateFusion`` and ``EarlyFusion`` learn from the raw views and a target; with
``decompose_benchmark`` their held-out scores give the unique, redundant and
synergistic terms (``embpy.tl.fusion.decomposition``). Score-level helpers (``fuse_scores``, ``fuse_ranks``)
combine labelled score tables. PyTorch is imported only when a model is fitted.
"""

from ._base import BaseFusion, FusionConfig
from ._views import align_views, subset_views, view_from_store, views_from_anndata
from .ensemble import fuse_ranks, fuse_scores
from .neural import EarlyFusion, LateFusion

__all__ = [
    "BaseFusion",
    "FusionConfig",
    "EarlyFusion",
    "LateFusion",
    "align_views",
    "fuse_ranks",
    "fuse_scores",
    "view_from_store",
    "views_from_anndata",
    "subset_views",
]
