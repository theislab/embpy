"""Combine embpy AnnData outputs that were produced separately (e.g. one per model env)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix

from .exporters import _init_embedding_uns

_PLACEHOLDERS = {"embpy_placeholder_obs", "embpy_placeholder_feature"}  # see exporters._standalone_anndata_many


def _union_frame(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    real = [f for f in frames if not set(f.index) <= _PLACEHOLDERS]
    if len({f.index.name for f in real}) > 1:
        raise ValueError(
            f"merge_embeddings: inputs use different id schemes {sorted({str(f.index.name) for f in real})}."
        )
    frames = real or frames[:1]
    out = reduce(lambda a, b: a.combine_first(b), frames)  # first input wins on conflicting annotation values
    return out.reindex(list(dict.fromkeys(n for f in frames for n in f.index))).rename_axis(frames[0].index.name)


def _reindex(m: Any, src: pd.Index, dst: pd.Index) -> np.ndarray:
    m = np.asarray(m)
    out = np.full((len(dst), m.shape[1]), np.nan, dtype=np.result_type(m.dtype, np.float32))
    pos = dst.get_indexer(src)
    out[pos[pos >= 0]] = m[pos >= 0]
    return out


def _add(out: AnnData, a: AnnData, shared: set[str], *, aligned: bool) -> None:
    """Copy the embpy embedding keys of ``a`` (those in ``a.uns["embeddings"]``) into ``out``, except ``shared``.

    ``aligned``: ``a`` has exactly ``out``'s obs/var names, so matrices are copied as they are (names may repeat).
    """
    for k, block in a.uns.get("embeddings", {}).items():
        if k in shared:  # carried by the common input AnnData, already in out
            continue
        if k in out.uns["embeddings"]:
            raise ValueError(f"merge_embeddings: embedding key {k!r} appears in more than one input.")
        out.uns["embeddings"][k] = block
        if k in a.obsm:
            out.obsm[k] = np.asarray(a.obsm[k]) if aligned else _reindex(a.obsm[k], a.obs_names, out.obs_names)
        elif k in a.varm:
            out.varm[k] = np.asarray(a.varm[k]) if aligned else _reindex(a.varm[k], a.var_names, out.var_names)
        else:  # stored in .uns (perturbation / isoform payloads)
            for c in ("uns_embeddings", "perturbations"):
                if k in a.uns.get(c, {}):
                    out.uns[c][k] = a.uns[c][k]
        if k in a.uns:
            out.uns[k] = a.uns[k]


def merge_embeddings(adatas: Sequence[AnnData]) -> AnnData:
    """Merge embpy outputs of the same entities, one embedding key at a time.

    Standalone outputs (embpy-built AnnData with a placeholder ``.X``) are outer-joined on their ids: each
    embedding is re-indexed to the union, with ``NaN`` rows where a model dropped an id. Outputs attached to a
    user AnnData (``.h5ad`` input) must share its obs/var names; the first is kept whole (``.X``, layers, ...)
    and the others contribute only their embedding keys. A key in two inputs is an error, unless every input carries it
    unchanged (same ids and values), e.g. from a common input embedded earlier: then it is kept once.
    """
    if not adatas:
        raise ValueError("merge_embeddings: need at least one AnnData.")
    first, *rest = adatas

    # a key every input carries unchanged (same ids, same values) came with a common input (an earlier embpy run on
    # it), not from these models: keep it once. The same key with other ids or values (e.g. shards) is a clash.
    def _same(a: AnnData, k: str) -> bool:
        for attr, names in (("obsm", "obs_names"), ("varm", "var_names")):
            if k in getattr(first, attr) or k in getattr(a, attr):
                if k not in getattr(first, attr) or k not in getattr(a, attr):
                    return False
                return getattr(a, names).equals(getattr(first, names)) and np.array_equal(
                    np.asarray(getattr(a, attr)[k]), np.asarray(getattr(first, attr)[k]), equal_nan=True
                )
        try:  # .uns-stored payloads; dicts holding arrays cannot be compared with ==: treat as different (a clash)
            return bool(a.uns["embeddings"][k] == first.uns["embeddings"][k])
        except ValueError:
            return False

    common = set.intersection(*(set(a.uns.get("embeddings", {})) for a in adatas)) if rest else set()
    shared = {k for k in common if all(_same(a, k) for a in rest)}
    if all("placeholder_X" in a.uns for a in adatas):
        obs, var = _union_frame([a.obs for a in adatas]), _union_frame([a.var for a in adatas])
        out = AnnData(X=csr_matrix((len(obs), len(var)), dtype=np.float32), obs=obs, var=var)
        _init_embedding_uns(out, placeholder=True)
        _add(out, first, set(), aligned=False)
        aligned = False
    elif any("placeholder_X" in a.uns for a in adatas):
        raise ValueError("merge_embeddings: cannot mix standalone outputs (table input) with AnnData-attached ones.")
    else:
        for a in rest:
            if not (a.obs_names.equals(first.obs_names) and a.var_names.equals(first.var_names)):
                raise ValueError("merge_embeddings: AnnData-attached inputs must share obs_names and var_names.")
        out = first.copy()
        _init_embedding_uns(out, placeholder=False)
        aligned = True
    for a in rest:
        _add(out, a, shared, aligned=aligned)
    return out
