"""Combine standalone embpy AnnData outputs that were produced separately (e.g. one per model env)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix

from .exporters import _init_embedding_uns

_PLACEHOLDERS = {"embpy_placeholder_obs", "embpy_placeholder_feature"}
_COLLECTIONS = ("embeddings", "uns_embeddings", "perturbations")


def _union_frame(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    names = list(dict.fromkeys(n for f in frames for n in f.index))
    real = [n for n in names if n not in _PLACEHOLDERS]
    out = reduce(lambda a, b: a.combine_first(b), frames).reindex(real or names)
    out.index.name = next((f.index.name for f in frames if not set(f.index) <= _PLACEHOLDERS), frames[0].index.name)
    return out


def _reindex(m: np.ndarray, src: pd.Index, dst: pd.Index) -> np.ndarray:
    out = np.full((len(dst), m.shape[1]), np.nan, dtype=np.float32)
    pos = dst.get_indexer(src)
    out[pos[pos >= 0]] = np.asarray(m)[pos >= 0]
    return out


def merge_embeddings(adatas: Sequence[AnnData]) -> AnnData:
    """Outer-join standalone embpy AnnData objects on their entity ids.

    ``.obsm``/``.varm`` matrices are re-indexed to the union of ids (NaN rows where a model
    dropped an id) and the ``.uns`` embedding blocks are unioned. Keys must not collide:
    embpy keys embed entity type, model and pooling, so the same model twice is an error.
    """
    if not adatas:
        raise ValueError("merge_embeddings: need at least one AnnData.")
    obs, var = _union_frame([a.obs for a in adatas]), _union_frame([a.var for a in adatas])
    out = AnnData(X=csr_matrix((len(obs), len(var)), dtype=np.float32), obs=obs, var=var)
    _init_embedding_uns(out, placeholder=True)
    for a in adatas:
        for attr, src, dst in (("obsm", a.obs_names, out.obs_names), ("varm", a.var_names, out.var_names)):
            for k, m in getattr(a, attr).items():
                if k in getattr(out, attr):
                    raise ValueError(f"merge_embeddings: embedding key {k!r} appears in more than one input.")
                getattr(out, attr)[k] = _reindex(m, src, dst)
        for c in _COLLECTIONS:
            out.uns[c].update(a.uns.get(c, {}))
        for k in a.uns.get("embeddings", {}):
            if k in a.uns:
                out.uns[k] = a.uns[k]
    return out
