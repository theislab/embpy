"""Local TSI / QSI: ordinal agreement inside each anchor's k-nearest-neighbour union.

Standard TSI and QSI are global: the points compared with an anchor are drawn from
the whole dataset. The local versions restrict them to a neighbourhood:

1. For anchor ``i``, take its ``k`` nearest neighbours in X, ``N_X(i)``, and in Y,
   ``N_Y(i)``.
2. The neighbourhood is the union ``U(i) = N_X(i) | N_Y(i)``: ``k`` points when both
   spaces agree, up to ``2k`` when they share no neighbour. A point that is a
   neighbour in only one space is far away in the other, so it produces disagreements;
   the union keeps them, where the intersection would hide them.
3. Local TSI compares triplets ``(i, j, k)`` with ``j, k`` in ``U(i)``; local QSI
   compares quadruplets of distinct points from ``U(i) | {i}``.

Counting backends. The per-anchor count of agreeing pairs is a Kendall-type
concordance. ``backend="reference"`` computes it with the authors' code
(``efficient_concordant_rank_computation`` and their predicates, from
https://github.com/diogosoares22/ordinal-similarity-metrics; installation in
:mod:`embpy.tl.ordinal_reference`). ``backend="embpy"`` uses embpy's own tie-exact
concordance (:mod:`embpy.tl.alignment`), so nothing beyond embpy is needed. The
default, ``"auto"``, uses the authors' code whenever it is installed and embpy's
otherwise. Both give the same numbers; the test suite checks this whenever the
reference is installed. At ``k = n - 1`` the local
scores equal the paper's global TSI and QSI.

Reference: Soares, Gawade, Dittadi & Szczurek. *Scalable and Interpretable
Representation Alignment with Ordinal Similarity* (ICML 2026, arXiv:2606.16379).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import hypergeom

from embpy.tl.alignment import _concordance
from embpy.tl.ordinal_reference import INSTALL_HINT, _callable, reference_available

__all__ = [
    "analytic_tsi_null",
    "knn_union",
    "local_profile",
    "local_qsi",
    "local_tsi",
    "permutation_null",
]

Metric = str | Callable[[np.ndarray, np.ndarray], float]
Backend = Literal["auto", "embpy", "reference"]

#: Anchors per block when computing neighbours, so memory stays at
#: ``_CHUNK * n`` distances instead of ``n * n``.
_CHUNK = 1024


def _knn_indices(Z: np.ndarray, k: int, metric: Metric) -> np.ndarray:
    """``(n, k)`` indices of each row's ``k`` nearest other rows in ``Z``.

    The anchor itself is excluded even when other rows are exact duplicates of it.
    Ties at the k-th distance are broken by the lower row index (stable sort), so the
    result is deterministic.
    """
    n = Z.shape[0]
    out = np.empty((n, k), dtype=np.intp)
    for start in range(0, n, _CHUNK):
        stop = min(start + _CHUNK, n)
        D = cdist(Z[start:stop], Z, metric=metric)
        D[np.arange(stop - start), np.arange(start, stop)] = np.inf  # drop self
        out[start:stop] = np.argsort(D, axis=1, kind="stable")[:, :k]
    return out


def knn_union(
    X: Any,
    Y: Any,
    k: int,
    *,
    metric: Metric = "euclidean",
) -> tuple[list[np.ndarray], np.ndarray]:
    """Per anchor, the union of its ``k`` nearest neighbours in X and in Y.

    Parameters
    ----------
    X, Y
        ``(n, d_x)`` and ``(n, d_y)`` arrays describing the same ``n`` entities in the
        same order.
    k
        Neighbours per space, ``1 <= k <= n - 1``. ``k = n - 1`` makes every
        neighbourhood the whole dataset minus the anchor, i.e. the global metric.
    metric
        Distance for both spaces: a :func:`scipy.spatial.distance.cdist` name or a
        callable ``f(u, v) -> float``.

    Returns
    -------
    neighbourhoods
        List of ``n`` sorted index arrays; entry ``i`` is ``U(i)``, which never
        contains ``i`` and has between ``k`` and ``2k`` elements.
    overlap
        ``(n,)`` int array, ``|N_X(i) & N_Y(i)|``. ``len(U(i)) == 2k - overlap[i]``.
    """
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    if Xa.ndim != 2 or Ya.ndim != 2:
        raise ValueError(f"X and Y must be 2-D, got shapes {Xa.shape} and {Ya.shape}.")
    n = Xa.shape[0]
    if Ya.shape[0] != n:
        raise ValueError(f"X and Y must describe the same entities: got {n} and {Ya.shape[0]} rows.")
    if not (np.isfinite(Xa).all() and np.isfinite(Ya).all()):
        raise ValueError("X and Y must not contain NaN or Inf.")
    if not 1 <= k <= n - 1:
        raise ValueError(f"k must be in [1, n-1] = [1, {n - 1}], got {k}.")

    nx = _knn_indices(Xa, k, metric)
    ny = _knn_indices(Ya, k, metric)
    neighbourhoods = [np.union1d(nx[i], ny[i]) for i in range(n)]
    overlap = np.array([2 * k - len(u) for u in neighbourhoods], dtype=np.intp)
    return neighbourhoods, overlap


def _resolve_backend(backend: str) -> str:
    """``"auto"`` becomes ``"reference"`` when the authors' code is installed, else ``"embpy"``."""
    if backend not in ("auto", "embpy", "reference"):
        raise ValueError(f"backend must be 'auto', 'embpy' or 'reference', got {backend!r}.")
    if backend == "auto":
        return "reference" if reference_available() else "embpy"
    return backend


def _agreement(a: np.ndarray, b: np.ndarray, backend: Backend) -> float:
    """Fraction of pairs ``(p, q)``, ``p != q``, with ``sign(a_p - a_q) == sign(b_p - b_q)``.

    A pair tied in both sequences agrees, as in the authors' predicate. ``"embpy"`` uses
    embpy's tie-exact Kendall concordance; ``"reference"`` the authors'
    ``efficient_concordant_rank_computation``, which counts agreeing *ordered* pairs.
    """
    if backend == "embpy":
        return _concordance(a, b)
    try:
        from src.utils import efficient_concordant_rank_computation
    except ImportError as err:  # pragma: no cover - exercised only without the package
        raise ImportError(INSTALL_HINT) from err
    m = a.shape[0]
    return float(efficient_concordant_rank_computation(distances_x=a, distances_y=b)) / (m * (m - 1))


def _predicates(backend: Backend):
    """Triplet and quadruplet agreement checks for the sampled (``approx``) estimators."""
    if backend == "reference":
        try:
            from src.qsi import qsi_predicate
            from src.tsi import tsi_predicate
        except ImportError as err:  # pragma: no cover - exercised only without the package
            raise ImportError(INSTALL_HINT) from err
        return tsi_predicate, qsi_predicate

    def tsi_predicate(i, j, k, X, Y, d_x, d_y):
        return np.sign(d_x(X[i], X[j]) - d_x(X[i], X[k])) == np.sign(d_y(Y[i], Y[j]) - d_y(Y[i], Y[k]))

    def qsi_predicate(a, b, c, e, X, Y, d_x, d_y):
        return np.sign(d_x(X[a], X[b]) - d_x(X[c], X[e])) == np.sign(d_y(Y[a], Y[b]) - d_y(Y[c], Y[e]))

    return tsi_predicate, qsi_predicate


def _local_tsi_anchor(dx_row: np.ndarray, dy_row: np.ndarray, backend: Backend = "embpy") -> float:
    """Exact TSI of one anchor over its neighbourhood.

    Parameters
    ----------
    dx_row, dy_row
        Distances from the anchor ``i`` to the ``m`` points of ``U(i)``, in X and in Y,
        same order.

    Returns
    -------
    float
        Fraction of ordered pairs ``(j, k)``, ``j != k`` in ``U(i)``, on which X and Y
        agree about ``sign(d(i,j) - d(i,k))``. A pair tied in both spaces counts as
        agreement, as in the authors' predicate.

    Notes
    -----
    This is exactly the authors' per-anchor term of ``EfficientTSI``.
    """
    dx = np.asarray(dx_row, dtype=np.float64)
    dy = np.asarray(dy_row, dtype=np.float64)
    if dx.ndim != 1 or dx.shape != dy.shape:
        raise ValueError(f"dx_row and dy_row must be 1-D of equal length, got {dx.shape} and {dy.shape}.")
    m = dx.shape[0]
    if m < 2:
        raise ValueError(f"Need at least 2 neighbours to compare, got {m}.")
    return _agreement(dx, dy, backend)


def _check_square(D: np.ndarray, name: str) -> np.ndarray:
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"{name} must be a square distance matrix, got shape {D.shape}.")
    if not np.allclose(D, D.T):
        raise ValueError(f"{name} must be symmetric; the QSI correction assumes a symmetric distance.")
    return D


def _local_qsi_set(DX_sub: np.ndarray, DY_sub: np.ndarray, backend: Backend = "embpy") -> float:
    """Exact QSI over one point set, from its distance matrices in X and in Y.

    For local QSI the set is ``S = U(i) | {i}``; this function does not need to know
    which point is the anchor.

    Parameters
    ----------
    DX_sub, DY_sub
        ``(s, s)`` symmetric distance matrices of the same ``s >= 4`` points.

    Returns
    -------
    float
        Fraction of ordered quadruplets ``(a, b, c, d)`` of four distinct points on
        which X and Y agree about ``sign(d(a,b) - d(c,d))``.

    Notes
    -----
    Reproduces the authors' ``EfficientQSI`` line by line, but from given distance
    matrices and without its 8 worker processes (it runs ``EfficientTSI`` through
    pymp on every call, far too slow once per anchor):

    1. ``tsi_s`` -- TSI over ``S`` with every point of ``S`` as anchor (their
       ``EfficientTSI`` on ``S``), the mean of :func:`_local_tsi_anchor`.
    2. ``tau_adj`` -- concordance of the two condensed distance vectors (all
       ``P = s(s-1)/2`` pairs) over all ordered pairs of pairs, ``2 pos / (P (P-1))``.
       Those pairs of pairs include ones that share a point.
    3. ``QSI = (tau_adj - 4 / (s+1) * tsi_s) * (s+1) / (s-3)`` removes the
       shared-point pairs of pairs, which are exactly TSI comparisons, leaving
       quadruplets of four distinct points.
    """
    DX = _check_square(DX_sub, "DX_sub")
    DY = _check_square(DY_sub, "DY_sub")
    if DX.shape != DY.shape:
        raise ValueError(f"DX_sub and DY_sub must have the same shape, got {DX.shape} and {DY.shape}.")
    s = DX.shape[0]
    if s < 4:
        raise ValueError(f"QSI needs at least 4 points, got {s}.")

    # 1. TSI over S, every point an anchor.
    not_self = ~np.eye(s, dtype=bool)
    tsi_s = float(np.mean([_local_tsi_anchor(DX[a, not_self[a]], DY[a, not_self[a]], backend) for a in range(s)]))

    # 2. Concordance of all pairwise distances (upper triangle, as the authors do).
    upper = np.triu_indices(s, k=1)
    tau_adj = _agreement(DX[upper], DY[upper], backend)

    # 3. Remove the pairs of pairs that share a point.
    return float((tau_adj - (4 / (s + 1)) * tsi_s) * ((s + 1) / (s - 3)))


def _resolve_anchors(anchors: int | np.ndarray | None, n: int, rng: np.random.Generator) -> np.ndarray:
    """Anchor indices: all points (``None``), ``m`` random points (int) or explicit indices."""
    if anchors is None:
        return np.arange(n)
    if isinstance(anchors, int | np.integer):
        if not 1 <= anchors <= n:
            raise ValueError(f"anchors must be in [1, n] = [1, {n}], got {anchors}.")
        return np.sort(rng.choice(n, size=int(anchors), replace=False))
    idx = np.asarray(anchors, dtype=np.intp)
    if idx.ndim != 1 or idx.size == 0 or idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"anchors must be a non-empty 1-D array of indices in [0, {n - 1}].")
    return idx


def _n_samples(epsilon: float | None, delta: float | None, n_samples: int | None) -> int:
    """Hoeffding sample size, as in the authors' ApproxTSI/QSI (default eps = delta = 0.05)."""
    if n_samples is not None:
        if epsilon is not None or delta is not None:
            raise ValueError("Pass either n_samples or (epsilon, delta), not both.")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
        return int(n_samples)
    epsilon = 0.05 if epsilon is None else epsilon
    delta = 0.05 if delta is None else delta
    if not (0 < epsilon < 1 and 0 < delta < 1):
        raise ValueError(f"epsilon and delta must be in (0, 1), got {epsilon} and {delta}.")
    return int(np.ceil(np.log(2 / delta) / (2 * epsilon**2)))


def local_tsi(
    X: Any,
    Y: Any,
    k: int,
    *,
    metric: Metric = "euclidean",
    anchors: int | np.ndarray | None = None,
    method: Literal["exact", "approx"] = "exact",
    epsilon: float | None = None,
    delta: float | None = None,
    n_samples: int | None = None,
    seed: int = 0,
    return_per_anchor: bool = False,
    normalize: bool = True,
    null: Literal["analytic", "permutation"] = "analytic",
    n_perm: int = 10,
    backend: Backend = "auto",
) -> float | tuple[float, pd.DataFrame]:
    """Local Triplet Similarity Index: TSI inside each anchor's kNN union.

    For anchor ``i`` with neighbourhood ``U(i) = N_X(i) | N_Y(i)`` (see
    :func:`knn_union`), the fraction of pairs ``j, k`` in ``U(i)`` on which X and Y
    agree about which is closer to ``i``. Anchors are weighted equally.

    Parameters
    ----------
    X, Y
        ``(n, d_x)`` and ``(n, d_y)`` arrays of the same entities in the same order.
    k
        Neighbours per space, ``2 <= k <= n - 1``. ``k = n - 1`` gives the authors'
        global TSI exactly.
    metric
        Distance for both kNN and the comparisons (scipy name or callable).
    anchors
        ``None`` (default) uses every point; an int ``m`` uses ``m`` random points
        (seeded); an index array uses those points.
    method
        ``"exact"`` scores every pair in every neighbourhood. ``"approx"`` draws
        triplets: an anchor uniformly, then ``j != k`` uniformly from its ``U(i)``,
        checked with the TSI predicate (the authors' with ``backend="reference"``). The estimate is within
        ``epsilon`` of the exact value with probability ``1 - delta`` (default 0.05,
        0.05 -> 738 triplets), or uses exactly ``n_samples`` triplets.
    seed
        Seed for random anchors and for sampling.
    return_per_anchor
        Also return a DataFrame with one row per anchor: ``anchor``, ``tsi``,
        ``size`` (``|U(i)|``) and ``overlap`` (``|N_X(i) & N_Y(i)|``). Exact only.
    normalize
        ``True`` (default) returns ``(raw - null) / (1 - null)``: 0 means no better
        than unrelated spaces, 1 means every ordering kept, below 0 means worse than
        unrelated. ``False`` returns the raw fraction in ``[0, 1]``.
    null
        ``"analytic"`` (default) uses the exact expected score of unrelated spaces,
        :func:`analytic_tsi_null` -- free, and the same for every anchor.
        ``"permutation"`` averages ``n_perm`` row shuffles of Y
        (:func:`permutation_null`), as a cross-check.
    n_perm
        Shuffles for ``null="permutation"``; each costs one more full computation.
    backend
        ``"auto"`` (default: the authors' code when installed, else embpy's),
        ``"reference"`` or ``"embpy"``. All give the same results.

    Returns
    -------
    float, or (float, pandas.DataFrame)
        The local TSI, normalised unless ``normalize=False``. The raw value for
        unrelated spaces is well *below* 0.5, because points that are neighbours in
        only one space are systematically disagreed on; hence the normalisation. With
        ``return_per_anchor`` the table's ``tsi`` column is on the same scale, and
        ``table.attrs`` holds ``raw``, ``null_mean``, ``null_std`` and ``null``.
    """
    if k < 2:
        raise ValueError(f"local TSI needs k >= 2 so every neighbourhood has a pair to compare, got {k}.")
    if normalize:
        if null not in ("analytic", "permutation"):
            raise ValueError(f"null must be 'analytic' or 'permutation', got {null!r}.")
        fixed = (analytic_tsi_null(np.asarray(X).shape[0], k), 0.0) if null == "analytic" else None
        return _normalized(
            local_tsi,
            "tsi",
            X,
            Y,
            k,
            n_perm,
            return_per_anchor,
            fixed_null=fixed,
            metric=metric,
            anchors=anchors,
            method=method,
            epsilon=epsilon,
            delta=delta,
            n_samples=n_samples,
            seed=seed,
            backend=backend,
        )
    backend = _resolve_backend(backend)
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    if method not in ("exact", "approx"):
        raise ValueError(f"method must be 'exact' or 'approx', got {method!r}.")
    if method == "approx" and return_per_anchor:
        raise ValueError("return_per_anchor needs method='exact'.")

    neighbourhoods, overlap = knn_union(Xa, Ya, k, metric=metric)  # validates X, Y, k
    rng = np.random.default_rng(seed)
    idx = _resolve_anchors(anchors, Xa.shape[0], rng)

    if method == "exact":
        scores = np.empty(idx.size)
        for pos, i in enumerate(idx):
            u = neighbourhoods[i]
            dx = cdist(Xa[[i]], Xa[u], metric=metric)[0]
            dy = cdist(Ya[[i]], Ya[u], metric=metric)[0]
            scores[pos] = _local_tsi_anchor(dx, dy, backend)
        score = float(scores.mean())
        if not return_per_anchor:
            return score
        per_anchor = pd.DataFrame(
            {
                "anchor": idx,
                "tsi": scores,
                "size": [len(neighbourhoods[i]) for i in idx],
                "overlap": overlap[idx],
            }
        )
        return score, per_anchor

    tsi_predicate, _ = _predicates(backend)
    d = _callable(metric)
    agree = 0
    total = _n_samples(epsilon, delta, n_samples)
    for _ in range(total):
        i = idx[rng.integers(idx.size)]
        j, kk = rng.choice(neighbourhoods[i], size=2, replace=False)
        agree += bool(tsi_predicate(i, j, kk, Xa, Ya, d, d))
    return agree / total


def local_qsi(
    X: Any,
    Y: Any,
    k: int,
    *,
    metric: Metric = "euclidean",
    anchors: int | np.ndarray | None = None,
    method: Literal["exact", "approx"] = "exact",
    epsilon: float | None = None,
    delta: float | None = None,
    n_samples: int | None = None,
    seed: int = 0,
    return_per_anchor: bool = False,
    normalize: bool = True,
    n_perm: int = 10,
    backend: Backend = "auto",
) -> float | tuple[float, pd.DataFrame]:
    """Local Quadruplet Similarity Index: QSI inside each anchor's kNN union.

    For anchor ``i`` the point set is ``S(i) = U(i) | {i}`` (``k + 1`` to ``2k + 1``
    points, see :func:`knn_union`). Its score is the fraction of quadruplets of four
    distinct points of ``S(i)`` on which X and Y agree about ``sign(d(a,b) - d(c,d))``,
    computed by :func:`_local_qsi_set`. Anchors are weighted equally.

    Parameters are those of :func:`local_tsi`, except:

    k
        ``3 <= k <= n - 1``, so every ``S(i)`` has at least 4 points. ``k = n - 1``
        gives the authors' global QSI exactly.
    method
        ``"approx"`` draws an anchor uniformly, then four distinct points uniformly
        from its ``S(i)``, checked with the QSI predicate.
    return_per_anchor
        Table columns ``anchor``, ``qsi``, ``size`` (``|U(i)|``; ``|S(i)| = size + 1``)
        and ``overlap``. Exact only.

    Returns
    -------
    float, or (float, pandas.DataFrame)
        As for :func:`local_tsi`: normalised against a permutation null (0 = null,
        1 = perfect) unless ``normalize=False``.
    """
    if normalize:
        return _normalized(
            local_qsi,
            "qsi",
            X,
            Y,
            k,
            n_perm,
            return_per_anchor,
            metric=metric,
            anchors=anchors,
            method=method,
            epsilon=epsilon,
            delta=delta,
            n_samples=n_samples,
            seed=seed,
            backend=backend,
        )
    backend = _resolve_backend(backend)
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    if k < 3:
        raise ValueError(f"local QSI needs k >= 3 so every neighbourhood has 4 points, got {k}.")
    if method not in ("exact", "approx"):
        raise ValueError(f"method must be 'exact' or 'approx', got {method!r}.")
    if method == "approx" and return_per_anchor:
        raise ValueError("return_per_anchor needs method='exact'.")

    neighbourhoods, overlap = knn_union(Xa, Ya, k, metric=metric)  # validates X, Y, k
    rng = np.random.default_rng(seed)
    idx = _resolve_anchors(anchors, Xa.shape[0], rng)

    if method == "exact":
        scores = np.empty(idx.size)
        for pos, i in enumerate(idx):
            S = np.union1d(neighbourhoods[i], [i])  # U(i) plus the anchor
            DX = cdist(Xa[S], Xa[S], metric=metric)
            DY = cdist(Ya[S], Ya[S], metric=metric)
            scores[pos] = _local_qsi_set(DX, DY, backend)
        score = float(scores.mean())
        if not return_per_anchor:
            return score
        per_anchor = pd.DataFrame(
            {
                "anchor": idx,
                "qsi": scores,
                "size": [len(neighbourhoods[i]) for i in idx],
                "overlap": overlap[idx],
            }
        )
        return score, per_anchor

    _, qsi_predicate = _predicates(backend)
    d = _callable(metric)
    agree = 0
    total = _n_samples(epsilon, delta, n_samples)
    for _ in range(total):
        i = idx[rng.integers(idx.size)]
        a, b, c, e = rng.choice(np.union1d(neighbourhoods[i], [i]), size=4, replace=False)
        agree += bool(qsi_predicate(a, b, c, e, Xa, Ya, d, d))
    return agree / total


def permutation_null(
    fn: Callable[..., float],
    X: Any,
    Y: Any,
    k: int,
    *,
    n_perm: int = 10,
    seed: int = 0,
    **kwargs: Any,
) -> tuple[float, float]:
    """Raw score of ``fn`` when the pairing between X and Y is destroyed.

    Each round shuffles the rows of Y, so row ``i`` of X is paired with a random
    other entity, and recomputes ``fn(X, Y[perm], k, normalize=False, ...)``. The
    neighbourhood sizes and geometry of each space are kept; only the
    correspondence is broken.

    Parameters
    ----------
    fn
        :func:`local_tsi` or :func:`local_qsi`.
    X, Y, k
        As for ``fn``.
    n_perm
        Number of shuffles, ``>= 1``.
    seed
        Seeds the shuffles; also passed to ``fn``, so random anchors stay the same
        across shuffles and match the unshuffled run.
    **kwargs
        Forwarded to ``fn`` (``metric``, ``anchors``, ``method``, ...).

    Returns
    -------
    (mean, std)
        Mean and standard deviation of the raw score over the shuffles (std is 0.0
        when ``n_perm == 1``).
    """
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}.")
    Ya = np.asarray(Y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = [fn(X, Ya[rng.permutation(Ya.shape[0])], k, normalize=False, seed=seed, **kwargs) for _ in range(n_perm)]
    return float(np.mean(values)), float(np.std(values, ddof=1)) if n_perm > 1 else 0.0


def _normalized(
    fn: Callable[..., Any],
    column: str,
    X: Any,
    Y: Any,
    k: int,
    n_perm: int,
    return_per_anchor: bool,
    fixed_null: tuple[float, float] | None = None,
    **kwargs: Any,
) -> float | tuple[float, pd.DataFrame]:
    """``(raw - null) / (1 - null)`` for ``fn``'s score and, if asked, its per-anchor table.

    ``fixed_null = (mean, std)`` supplies the null (the analytic TSI null);
    otherwise it is estimated with :func:`permutation_null`.
    """
    result = fn(X, Y, k, normalize=False, return_per_anchor=return_per_anchor, **kwargs)
    if fixed_null is None:
        null_mean, null_std = permutation_null(fn, X, Y, k, n_perm=n_perm, **kwargs)
        method = "permutation"
    else:
        (null_mean, null_std), method = fixed_null, "analytic"
    if null_mean >= 1.0:
        raise ValueError("The null is 1.0, so the score cannot be normalised.")

    def scale(value):
        return (value - null_mean) / (1.0 - null_mean)

    if not return_per_anchor:
        return float(scale(result))
    raw, table = result
    table = table.copy()
    table[column] = scale(table[column])
    table.attrs.update(raw=raw, null_mean=null_mean, null_std=null_std, null=method)
    return float(scale(raw)), table


def local_profile(
    X: Any,
    Y: Any,
    ks: tuple[int | str, ...] = (10, 30, 100, "global"),
    *,
    metric: Metric = "euclidean",
    anchors: int | np.ndarray | None = None,
    method: Literal["exact", "approx"] = "exact",
    n_perm: int = 10,
    seed: int = 0,
    qsi: bool = True,
    tsi_null: Literal["analytic", "permutation"] = "analytic",
    backend: Backend = "auto",
) -> pd.DataFrame:
    """Normalised local TSI and QSI over a sweep of ``k``, from local to global.

    Parameters
    ----------
    X, Y
        ``(n, d_x)`` and ``(n, d_y)`` arrays of the same entities in the same order.
    ks
        Neighbourhood sizes; ``"global"`` means ``k = n - 1``, where both metrics
        equal the authors' global TSI / QSI (normalised).
    metric, anchors, method, n_perm, seed, backend
        Passed to :func:`local_tsi` and :func:`local_qsi`.
    qsi
        Also compute local QSI (the slower of the two). ``False`` leaves the column NaN.
    tsi_null
        Null for local TSI, as ``null`` in :func:`local_tsi`. Local QSI always uses
        the permutation null (``n_perm`` shuffles): it has no closed form.

    Returns
    -------
    pandas.DataFrame
        One row per entry of ``ks``, indexed by it (``k``), with columns:

        ``k_value``
            The ``k`` used (``n - 1`` for ``"global"``).
        ``tsi``, ``qsi``
            Normalised scores, 0 = unrelated, 1 = every ordering kept. ``qsi`` is NaN
            for ``k < 3`` or when ``qsi=False``.
        ``overlap``
            Mean ``|N_X(i) & N_Y(i)| / k``: the fraction of neighbours the two spaces
            share (mutual kNN). NaN for ``method="approx"``.
    """
    n = np.asarray(X).shape[0]
    rows = []
    for label in ks:
        if label == "global":
            k = n - 1
        elif isinstance(label, int | np.integer) and not isinstance(label, bool):
            k = int(label)
        else:
            raise ValueError(f"ks entries must be ints or 'global', got {label!r}.")
        common = {"metric": metric, "method": method, "n_perm": n_perm, "seed": seed, "backend": backend}

        if method == "exact":
            tsi_score, table = local_tsi(X, Y, k, anchors=anchors, return_per_anchor=True, null=tsi_null, **common)
            overlap = float((table["overlap"] / k).mean())
        else:
            tsi_score = local_tsi(X, Y, k, anchors=anchors, null=tsi_null, **common)
            overlap = float("nan")

        qsi_score = float("nan")
        if qsi and k >= 3:
            # At k = n - 1 every anchor's set S(i) is the whole dataset, in the real run
            # and in every shuffle, so one anchor already gives the exact value.
            qsi_anchors = 1 if k == n - 1 and method == "exact" else anchors
            qsi_score = local_qsi(X, Y, k, anchors=qsi_anchors, **common)

        rows.append({"k": label, "k_value": k, "tsi": tsi_score, "qsi": qsi_score, "overlap": overlap})
    return pd.DataFrame(rows).set_index("k")


def analytic_tsi_null(n: int, k: int) -> float:
    """Exact expected raw local TSI of one anchor when X and Y are unrelated.

    Unrelated means the orderings of distances from the anchor in X and in Y are
    independent uniform random orderings, which is what shuffling the rows of Y
    produces. The value depends only on ``n`` and ``k``.

    Derivation. With overlap ``o = |N_X & N_Y|``, ``U`` splits into ``C = N_X & N_Y``
    (``o`` points), ``A = N_X - N_Y`` and ``B = N_Y - N_X`` (``k - o`` each). An A-B
    pair always disagrees: A is in X's top k and B is not, while B is in Y's top k
    and A is not. Every other pair agrees with probability 1/2, because at least one
    of the two orderings is a fair coin independent of the other. Out of
    ``m (m - 1) / 2`` pairs, ``m = 2k - o``,

        f(o) = 1/2 - (k - o)^2 / ((2k - o)(2k - o - 1)).

    ``N_Y`` is a uniform random ``k``-subset of the other ``n - 1`` points, so
    ``o ~ Hypergeom(n - 1, k, k)`` and the null is ``sum_o P(o) f(o)``.

    Limits: ``k = n - 1`` gives 1/2 (the global null); fixed ``k`` with
    ``n -> inf`` gives ``(k - 1) / (2 (2k - 1))``, which tends to 1/4. Assumes no
    tied distances.

    Parameters
    ----------
    n
        Number of entities.
    k
        Neighbours per space, ``2 <= k <= n - 1``.
    """
    if not 2 <= k <= n - 1:
        raise ValueError(f"k must be in [2, n-1] = [2, {n - 1}], got {k}.")
    o = np.arange(k + 1)
    m = 2 * k - o
    f = 0.5 - (k - o) ** 2 / (m * (m - 1))
    p = hypergeom(n - 1, k, k).pmf(o)
    return float(np.sum(p * f))
