"""The authors' TSI/QSI reference, checked against the paper's definitions.

Skipped unless the reference package is installed (see :mod:`embpy.tl.ordinal_reference`).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from embpy.tl import ordinal_reference as ref

pytestmark = pytest.mark.skipif(not ref.reference_available(), reason="authors' TSI/QSI reference not installed")


def _dmat(X, metric="euclidean"):
    return squareform(pdist(X, metric=metric), checks=False)


def naive_tsi(DX, DY):
    """Paper definition: ordered triplets of distinct entities."""
    n = DX.shape[0]
    agree = total = 0
    for i, j, k in itertools.permutations(range(n), 3):
        agree += np.sign(DX[i, j] - DX[i, k]) == np.sign(DY[i, j] - DY[i, k])
        total += 1
    return agree / total


def naive_qsi(DX, DY):
    """Paper definition: ordered quadruplets of four distinct entities."""
    n = DX.shape[0]
    agree = total = 0
    for i, j, k, l in itertools.permutations(range(n), 4):
        agree += np.sign(DX[i, j] - DX[k, l]) == np.sign(DY[i, j] - DY[k, l])
        total += 1
    return agree / total


@pytest.fixture
def pair():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(11, 5))
    return X, X**3 + 0.3 * rng.normal(size=X.shape)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_exact_matches_paper_definition(pair, metric):
    X, Y = pair
    DX, DY = _dmat(X, metric), _dmat(Y, metric)
    assert ref.reference_tsi(X, Y, metric=metric) == pytest.approx(naive_tsi(DX, DY), abs=1e-12)
    assert ref.reference_qsi(X, Y, metric=metric) == pytest.approx(naive_qsi(DX, DY), abs=1e-12)


def test_identity_and_invariances():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6))
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    Y = 3.0 * X @ Q + 1.0
    assert ref.reference_tsi(X, Y) == pytest.approx(1.0)
    assert ref.reference_qsi(X, Y) == pytest.approx(1.0)


def test_unrelated_is_near_half():
    rng = np.random.default_rng(2)
    X, Y = rng.normal(size=(150, 8)), rng.normal(size=(150, 8))
    assert ref.reference_tsi(X, Y) == pytest.approx(0.5, abs=0.03)
    assert ref.reference_qsi(X, Y) == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("kind", ["tsi", "qsi"])
def test_approx_within_epsilon(kind):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 5))
    Y = X**3
    fn = getattr(ref, f"reference_{kind}")
    exact = fn(X, Y)
    approx = fn(X, Y, method="approx", epsilon=0.03, delta=0.01, n_threads=1)
    assert abs(approx - exact) < 0.03


def test_input_validation():
    with pytest.raises(ValueError, match="same entities"):
        ref.reference_tsi(np.zeros((5, 2)), np.zeros((6, 2)))
    with pytest.raises(ValueError, match="at least 4"):
        ref.reference_qsi(np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match="method"):
        ref.reference_tsi(np.eye(4), np.eye(4), method="fast")


def test_embpy_tsi_agrees_and_qsi_definition_differs(pair):
    """embpy's TSI is the paper's TSI; its QSI also counts pairs sharing an entity."""
    alignment = pytest.importorskip("embpy.tl.alignment")
    X, Y = pair
    assert alignment.tsi(X, Y, method="exact") == pytest.approx(ref.reference_tsi(X, Y), abs=1e-12)
    assert alignment.qsi(X, Y, method="exact") != pytest.approx(ref.reference_qsi(X, Y), abs=1e-6)
