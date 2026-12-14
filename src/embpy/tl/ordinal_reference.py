"""TSI / QSI computed by the authors' reference implementation.

Thin wrapper around https://github.com/diogosoares22/ordinal-similarity-metrics
(Soares, Gawade, Dittadi & Szczurek, *Scalable and Interpretable Representation
Alignment with Ordinal Similarity*, ICML 2026, arXiv:2606.16379). The package is not on
PyPI, so it is not a dependency of embpy; install it, without its ~66 training
dependencies, from the tested commit::

    pip install --no-deps "src @ git+https://github.com/diogosoares22/ordinal-similarity-metrics@79758ece4b97eeda98439542bbeb7c229f2bc2c9"
    pip install pymp-pypi

Its import name is ``src``.

* ``tsi`` -- triplets ``(i, j, k)``: do both representations agree on whether ``j``
  or ``k`` is closer to the anchor ``i``? Anchored, so it measures *local* structure.
* ``qsi`` -- quadruplets ``(i, j, k, l)`` of four distinct entities: do both agree on
  whether ``d(i,j) > d(k,l)``? No shared anchor, so it measures *global* geometry.

Both are 0.5 for unrelated representations and 1.0 when every ordering is kept.

Relation to :func:`embpy.tl.tsi` / :func:`embpy.tl.qsi`: embpy's TSI matches the
reference exactly. embpy's QSI averages over all pairs of distinct index pairs, including
pairs that share an entity (``(i, j)`` vs ``(i, k)``), whereas the paper's QSI requires
four distinct entities. The two differ by O(1/n): about 0.02 at n = 12 and below 0.006 at
n = 30 on the cases in ``tests/embpy/tl/test_ordinal_reference.py``. Use this module, or
:func:`embpy.tl.local_qsi` with ``k = n - 1``, when the numbers must be the paper's QSI.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np

__all__ = ["REFERENCE_COMMIT", "reference_available", "reference_qsi", "reference_tsi"]

#: Commit of diogosoares22/ordinal-similarity-metrics that embpy is tested against.
REFERENCE_COMMIT = "79758ece4b97eeda98439542bbeb7c229f2bc2c9"

INSTALL_HINT = (
    "The authors' TSI/QSI reference is not installed. Run "
    '`pip install --no-deps "src @ git+https://github.com/diogosoares22/ordinal-similarity-metrics@'
    f'{REFERENCE_COMMIT}" && pip install pymp-pypi`.'
)

Metric = str | Callable[[np.ndarray, np.ndarray], float]


def reference_available() -> bool:
    """Whether the reference package (import name ``src``) and ``pymp`` are importable."""
    try:
        _import_reference()
    except ImportError:
        return False
    return True


def _import_reference():
    try:
        import pymp  # noqa: F401
        from src.data import RepresentationPair
        from src.qsi import ApproxQSI, EfficientQSI
        from src.tsi import ApproxTSI, EfficientTSI
    except ImportError as err:  # pragma: no cover - exercised only without the package
        raise ImportError(INSTALL_HINT) from err
    return RepresentationPair, EfficientTSI, ApproxTSI, EfficientQSI, ApproxQSI


def _as_pair(X: Any, Y: Any) -> tuple[np.ndarray, np.ndarray]:
    Xa, Ya = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if Xa.ndim != 2 or Ya.ndim != 2:
        raise ValueError(f"X and Y must be 2-D, got shapes {Xa.shape} and {Ya.shape}.")
    if Xa.shape[0] != Ya.shape[0]:
        raise ValueError(f"X and Y must describe the same entities: got {Xa.shape[0]} and {Ya.shape[0]} rows.")
    if not (np.isfinite(Xa).all() and np.isfinite(Ya).all()):
        raise ValueError("X and Y must not contain NaN or Inf.")
    return Xa, Ya


def _callable(metric: Metric) -> Callable[[np.ndarray, np.ndarray], float]:
    """The sampled estimators call ``d(u, v)`` directly, so string metrics need a function."""
    if callable(metric):
        return metric
    from scipy.spatial import distance

    fn = getattr(distance, metric, None)
    if fn is None or not callable(fn):
        raise ValueError(f"Unknown distance {metric!r}; pass a scipy.spatial.distance name or a callable.")
    return fn


def _compute(
    kind: Literal["tsi", "qsi"],
    X: Any,
    Y: Any,
    metric: Metric,
    method: Literal["exact", "approx"],
    epsilon: float | None,
    delta: float | None,
    n_samples: int | None,
    seed: int,
    n_threads: int,
) -> float:
    RepresentationPair, EfficientTSI, ApproxTSI, EfficientQSI, ApproxQSI = _import_reference()
    Xa, Ya = _as_pair(X, Y)
    min_n = 3 if kind == "tsi" else 4
    if Xa.shape[0] < min_n:
        raise ValueError(f"{kind.upper()} needs at least {min_n} entities, got {Xa.shape[0]}.")

    if method == "exact":
        euclidean = metric == "euclidean"
        # The exact paths hand d_x/d_y to sklearn.pairwise_distances, which accepts
        # both metric names and callables.
        pair = RepresentationPair(X=Xa, Y=Ya, d_x=metric, d_y=metric)
        est = EfficientTSI(euclidean=euclidean) if kind == "tsi" else EfficientQSI(euclidean=euclidean)
    elif method == "approx":
        if n_samples is None and (epsilon is None or delta is None):
            epsilon, delta = 0.05, 0.05
        fn = _callable(metric)
        pair = RepresentationPair(X=Xa, Y=Ya, d_x=fn, d_y=fn)
        cls = ApproxTSI if kind == "tsi" else ApproxQSI
        est = cls(n_samples=n_samples, epsilon=epsilon, delta=delta, n_threads=n_threads, seed=seed)
    else:
        raise ValueError(f"method must be 'exact' or 'approx', got {method!r}.")
    return float(est(pair))


def reference_tsi(
    X: Any,
    Y: Any,
    *,
    metric: Metric = "euclidean",
    method: Literal["exact", "approx"] = "exact",
    epsilon: float | None = None,
    delta: float | None = None,
    n_samples: int | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> float:
    """Global Triplet Similarity Index, computed by the authors' ``EfficientTSI`` / ``ApproxTSI``.

    ``method="exact"`` is O(N^2 log N); ``"approx"`` samples triplets so the estimate is
    within ``epsilon`` of the exact value with probability ``1 - delta`` (default
    0.05 / 0.05), or uses exactly ``n_samples`` triplets.
    """
    return _compute("tsi", X, Y, metric, method, epsilon, delta, n_samples, seed, n_threads)


def reference_qsi(
    X: Any,
    Y: Any,
    *,
    metric: Metric = "euclidean",
    method: Literal["exact", "approx"] = "exact",
    epsilon: float | None = None,
    delta: float | None = None,
    n_samples: int | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> float:
    """Global Quadruplet Similarity Index, computed by the authors' ``EfficientQSI`` / ``ApproxQSI``.

    The exact path materialises the full N x N distance matrix and sorts its
    N(N-1)/2 upper triangle, so prefer ``method="approx"`` above a few thousand rows.
    The reference assumes a symmetric distance.
    """
    return _compute("qsi", X, Y, metric, method, epsilon, delta, n_samples, seed, n_threads)
