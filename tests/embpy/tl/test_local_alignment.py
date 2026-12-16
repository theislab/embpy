"""Local TSI / QSI on k-nearest-neighbour unions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from embpy.tl import local_alignment as lo
from embpy.tl import ordinal_reference as ref

# ---------------------------------------------------------------------------
# knn_union
# ---------------------------------------------------------------------------


def _brute_knn(Z, k):
    D = cdist(Z, Z)
    np.fill_diagonal(D, np.inf)
    return [set(np.argsort(D[i], kind="stable")[:k]) for i in range(len(Z))]


def test_knn_union_matches_brute_force():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(30, 4)), rng.normal(size=(30, 6))
    U, overlap = lo.knn_union(X, Y, 5)
    bx, by = _brute_knn(X, 5), _brute_knn(Y, 5)
    for i in range(30):
        assert set(U[i]) == bx[i] | by[i]
        assert overlap[i] == len(bx[i] & by[i])
        assert len(U[i]) == 10 - overlap[i]
        assert i not in U[i]


def test_knn_union_identical_spaces_have_size_k():
    X = np.random.default_rng(1).normal(size=(25, 3))
    U, overlap = lo.knn_union(X, X @ np.diag([2.0, 2.0, 2.0]), 4)  # scaling keeps order
    assert all(len(u) == 4 for u in U)
    assert (overlap == 4).all()


def test_knn_union_k_max_is_everyone_else():
    X = np.random.default_rng(2).normal(size=(12, 3))
    Y = np.random.default_rng(3).normal(size=(12, 3))
    U, _ = lo.knn_union(X, Y, 11)
    for i, u in enumerate(U):
        np.testing.assert_array_equal(u, np.delete(np.arange(12), i))


def test_knn_union_excludes_self_with_duplicates_and_breaks_ties_by_index():
    X = np.zeros((5, 2))  # all rows identical: every distance ties
    U, _ = lo.knn_union(X, X, 2)
    assert list(U[0]) == [1, 2]
    assert list(U[3]) == [0, 1]
    assert all(i not in u for i, u in enumerate(U))


def test_knn_union_chunking_gives_same_result(monkeypatch):
    rng = np.random.default_rng(4)
    X, Y = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
    full, _ = lo.knn_union(X, Y, 6)
    monkeypatch.setattr(lo, "_CHUNK", 7)
    chunked, _ = lo.knn_union(X, Y, 6)
    assert all(np.array_equal(a, b) for a, b in zip(full, chunked, strict=True))


def test_knn_union_cosine_metric():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20, 4))
    _, overlap = lo.knn_union(X, 3.0 * X, 3, metric="cosine")  # cosine ignores scale
    assert (overlap == 3).all()


@pytest.mark.parametrize("k", [0, 10])
def test_knn_union_rejects_bad_k(k):
    with pytest.raises(ValueError, match="k must be"):
        lo.knn_union(np.zeros((10, 2)), np.zeros((10, 2)), k)


def test_knn_union_rejects_mismatched_rows():
    with pytest.raises(ValueError, match="same entities"):
        lo.knn_union(np.zeros((5, 2)), np.zeros((6, 2)), 2)


# ---------------------------------------------------------------------------
# _local_tsi_anchor
# ---------------------------------------------------------------------------

needs_reference = pytest.mark.skipif(not ref.reference_available(), reason="authors' TSI/QSI reference not installed")


def _brute_anchor_tsi(dx, dy):
    m = len(dx)
    agree = sum(np.sign(dx[j] - dx[k]) == np.sign(dy[j] - dy[k]) for j in range(m) for k in range(m) if j != k)
    return agree / (m * (m - 1))


def test_local_tsi_anchor_matches_brute_force():
    rng = np.random.default_rng(10)
    for m in (2, 3, 7, 20):
        dx, dy = rng.random(m), rng.random(m)
        assert lo._local_tsi_anchor(dx, dy) == pytest.approx(_brute_anchor_tsi(dx, dy), abs=1e-12)


def test_local_tsi_anchor_with_ties():
    rng = np.random.default_rng(11)
    dx, dy = rng.integers(0, 3, 15).astype(float), rng.integers(0, 3, 15).astype(float)
    assert lo._local_tsi_anchor(dx, dy) == pytest.approx(_brute_anchor_tsi(dx, dy), abs=1e-12)


def test_local_tsi_anchor_extremes():
    d = np.arange(1.0, 9.0)
    assert lo._local_tsi_anchor(d, 5 * d + 2) == pytest.approx(1.0)  # same order
    assert lo._local_tsi_anchor(d, -d) == pytest.approx(0.0)  # reversed order


@needs_reference
def test_local_tsi_anchor_global_equals_authors_tsi():
    """With U(i) = everyone else, the anchor average is the authors' global TSI."""
    rng = np.random.default_rng(12)
    X = rng.normal(size=(25, 4))
    Y = X**3 + 0.3 * rng.normal(size=X.shape)
    DX, DY = cdist(X, X), cdist(Y, Y)
    others = [np.delete(np.arange(25), i) for i in range(25)]
    local = np.mean([lo._local_tsi_anchor(DX[i, u], DY[i, u]) for i, u in enumerate(others)])
    assert local == pytest.approx(ref.reference_tsi(X, Y), abs=1e-12)


def test_local_tsi_anchor_rejects_bad_input():
    with pytest.raises(ValueError, match="at least 2"):
        lo._local_tsi_anchor(np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="equal length"):
        lo._local_tsi_anchor(np.ones(3), np.ones(4))


# ---------------------------------------------------------------------------
# _local_qsi_set
# ---------------------------------------------------------------------------


def _brute_qsi(DX, DY):
    """Paper definition: ordered quadruplets of four distinct points."""
    from itertools import permutations

    agree = total = 0
    for a, b, c, d in permutations(range(DX.shape[0]), 4):
        agree += np.sign(DX[a, b] - DX[c, d]) == np.sign(DY[a, b] - DY[c, d])
        total += 1
    return agree / total


@pytest.mark.parametrize("s", [4, 5, 9])
def test_local_qsi_set_matches_brute_force(s):
    rng = np.random.default_rng(20 + s)
    X = rng.normal(size=(s, 3))
    Y = X**3 + 0.4 * rng.normal(size=X.shape)
    DX, DY = cdist(X, X), cdist(Y, Y)
    assert lo._local_qsi_set(DX, DY) == pytest.approx(_brute_qsi(DX, DY), abs=1e-12)


def test_local_qsi_set_with_ties():
    rng = np.random.default_rng(30)
    X, Y = rng.integers(0, 3, (8, 2)).astype(float), rng.integers(0, 3, (8, 2)).astype(float)
    DX, DY = cdist(X, X, "cityblock"), cdist(Y, Y, "cityblock")
    assert lo._local_qsi_set(DX, DY) == pytest.approx(_brute_qsi(DX, DY), abs=1e-12)


@needs_reference
def test_local_qsi_set_equals_authors_efficient_qsi():
    """On a subset S, identical to the authors' EfficientQSI run on X[S], Y[S]."""
    rng = np.random.default_rng(31)
    X = rng.normal(size=(60, 5))
    Y = np.tanh(X) + 0.2 * rng.normal(size=X.shape)
    S = np.sort(rng.choice(60, size=23, replace=False))
    got = lo._local_qsi_set(cdist(X[S], X[S]), cdist(Y[S], Y[S]))
    assert got == pytest.approx(ref.reference_qsi(X[S], Y[S]), abs=1e-12)


def test_local_qsi_set_identical_is_one():
    X = np.random.default_rng(32).normal(size=(15, 4))
    D = cdist(X, X)
    assert lo._local_qsi_set(D, 2.0 * D) == pytest.approx(1.0)


def test_local_qsi_set_rejects_bad_input():
    D = cdist(np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match="at least 4"):
        lo._local_qsi_set(D, D)
    with pytest.raises(ValueError, match="square"):
        lo._local_qsi_set(np.ones((4, 5)), np.ones((4, 5)))
    A = np.random.default_rng(0).random((5, 5))
    with pytest.raises(ValueError, match="symmetric"):
        lo._local_qsi_set(A, A)


# ---------------------------------------------------------------------------
# local_tsi
# ---------------------------------------------------------------------------


@pytest.fixture
def related():
    rng = np.random.default_rng(40)
    X = rng.normal(size=(50, 4))
    return X, X**3 + 0.5 * rng.normal(size=X.shape)


def _brute_local_tsi(X, Y, k):
    """Definition straight from the plan: kNN union, then all ordered pairs (j, k)."""
    bx, by = _brute_knn(X, k), _brute_knn(Y, k)
    DX, DY = cdist(X, X), cdist(Y, Y)
    scores = []
    for i in range(len(X)):
        u = sorted(bx[i] | by[i])
        scores.append(_brute_anchor_tsi(DX[i, u], DY[i, u]))
    return np.mean(scores)


@pytest.mark.parametrize("k", [2, 5, 15])
def test_local_tsi_matches_brute_force(related, k):
    X, Y = related
    assert lo.local_tsi(X, Y, k, normalize=False) == pytest.approx(_brute_local_tsi(X, Y, k), abs=1e-12)


@needs_reference
def test_local_tsi_k_max_equals_authors_global_tsi(related):
    X, Y = related
    assert lo.local_tsi(X, Y, len(X) - 1, normalize=False) == pytest.approx(ref.reference_tsi(X, Y), abs=1e-12)


def test_local_tsi_identical_is_one():
    X = np.random.default_rng(41).normal(size=(30, 3))
    assert lo.local_tsi(X, 4.0 * X + 1.0, 5) == pytest.approx(1.0)


def test_local_tsi_per_anchor_table(related):
    X, Y = related
    score, table = lo.local_tsi(X, Y, 6, return_per_anchor=True, normalize=False)
    assert list(table.columns) == ["anchor", "tsi", "size", "overlap"]
    assert len(table) == len(X)
    assert score == pytest.approx(table["tsi"].mean())
    assert ((table["size"] >= 6) & (table["size"] <= 12)).all()
    assert (table["size"] == 12 - table["overlap"]).all()


def test_local_tsi_anchor_subsets(related):
    X, Y = related
    _, table = lo.local_tsi(X, Y, 6, return_per_anchor=True, normalize=False)
    chosen = np.array([3, 10, 41])
    assert lo.local_tsi(X, Y, 6, anchors=chosen, normalize=False) == pytest.approx(table["tsi"].iloc[chosen].mean())
    _, sub = lo.local_tsi(X, Y, 6, anchors=20, seed=1, return_per_anchor=True, normalize=False)
    assert len(sub) == 20 and sub["anchor"].is_unique
    _, again = lo.local_tsi(X, Y, 6, anchors=20, seed=1, return_per_anchor=True, normalize=False)
    assert sub.equals(again)


def test_local_tsi_approx_within_epsilon(related):
    X, Y = related
    exact = lo.local_tsi(X, Y, 8, normalize=False)
    approx = lo.local_tsi(X, Y, 8, method="approx", epsilon=0.03, delta=0.01, seed=2, normalize=False)
    assert abs(approx - exact) < 0.03


def test_local_tsi_rejects_bad_input(related):
    X, Y = related
    with pytest.raises(ValueError, match="k >= 2"):
        lo.local_tsi(X, Y, 1)
    with pytest.raises(ValueError, match="method"):
        lo.local_tsi(X, Y, 5, method="fast")
    with pytest.raises(ValueError, match="exact"):
        lo.local_tsi(X, Y, 5, method="approx", return_per_anchor=True)
    with pytest.raises(ValueError, match="anchors"):
        lo.local_tsi(X, Y, 5, anchors=0)
    with pytest.raises(ValueError, match="either n_samples"):
        lo.local_tsi(X, Y, 5, method="approx", n_samples=10, epsilon=0.1)


# ---------------------------------------------------------------------------
# local_qsi
# ---------------------------------------------------------------------------


def _brute_local_qsi(X, Y, k):
    """Definition from the plan: S(i) = kNN union plus the anchor, then distinct quadruplets."""
    bx, by = _brute_knn(X, k), _brute_knn(Y, k)
    DX, DY = cdist(X, X), cdist(Y, Y)
    scores = []
    for i in range(len(X)):
        S = sorted(bx[i] | by[i] | {i})
        scores.append(_brute_qsi(DX[np.ix_(S, S)], DY[np.ix_(S, S)]))
    return np.mean(scores)


@pytest.mark.parametrize("k", [3, 4])
def test_local_qsi_matches_brute_force(k):
    rng = np.random.default_rng(50 + k)
    X = rng.normal(size=(14, 3))
    Y = X**3 + 0.5 * rng.normal(size=X.shape)
    assert lo.local_qsi(X, Y, k, normalize=False) == pytest.approx(_brute_local_qsi(X, Y, k), abs=1e-12)


@needs_reference
def test_local_qsi_k_max_equals_authors_global_qsi(related):
    X, Y = related
    assert lo.local_qsi(X, Y, len(X) - 1, normalize=False) == pytest.approx(ref.reference_qsi(X, Y), abs=1e-12)


def test_local_qsi_identical_is_one():
    X = np.random.default_rng(51).normal(size=(30, 3))
    assert lo.local_qsi(X, 4.0 * X + 1.0, 5) == pytest.approx(1.0)


def test_local_qsi_per_anchor_table_and_subsets(related):
    X, Y = related
    score, table = lo.local_qsi(X, Y, 6, return_per_anchor=True, normalize=False)
    assert list(table.columns) == ["anchor", "qsi", "size", "overlap"]
    assert score == pytest.approx(table["qsi"].mean())
    assert (table["size"] == 12 - table["overlap"]).all()
    chosen = np.array([0, 7, 33])
    assert lo.local_qsi(X, Y, 6, anchors=chosen, normalize=False) == pytest.approx(table["qsi"].iloc[chosen].mean())


def test_local_qsi_approx_within_epsilon(related):
    X, Y = related
    exact = lo.local_qsi(X, Y, 8, normalize=False)
    approx = lo.local_qsi(X, Y, 8, method="approx", epsilon=0.03, delta=0.01, seed=3, normalize=False)
    assert abs(approx - exact) < 0.03


def test_local_qsi_rejects_bad_input(related):
    X, Y = related
    with pytest.raises(ValueError, match="k >= 3"):
        lo.local_qsi(X, Y, 2)
    with pytest.raises(ValueError, match="exact"):
        lo.local_qsi(X, Y, 5, method="approx", return_per_anchor=True)


# ---------------------------------------------------------------------------
# permutation_null and normalisation
# ---------------------------------------------------------------------------


def test_permutation_null_is_score_of_shuffled_pairing(related):
    X, Y = related
    mean, std = lo.permutation_null(lo.local_tsi, X, Y, 6, n_perm=3, seed=5)
    rng = np.random.default_rng(5)
    by_hand = [lo.local_tsi(X, Y[rng.permutation(len(Y))], 6, normalize=False, seed=5) for _ in range(3)]
    assert mean == pytest.approx(np.mean(by_hand))
    assert std == pytest.approx(np.std(by_hand, ddof=1))


def test_permutation_null_global_is_near_half():
    rng = np.random.default_rng(60)
    X, Y = rng.normal(size=(120, 5)), rng.normal(size=(120, 5))
    mean, _ = lo.permutation_null(lo.local_tsi, X, Y, 119, n_perm=3)
    assert mean == pytest.approx(0.5, abs=0.03)


def test_local_null_is_well_below_half():
    """The reason for normalising: unrelated spaces score ~0.25 raw at small k."""
    rng = np.random.default_rng(61)
    X, Y = rng.normal(size=(200, 8)), rng.normal(size=(200, 8))
    mean, _ = lo.permutation_null(lo.local_tsi, X, Y, 10, n_perm=3)
    assert mean < 0.35


@pytest.mark.parametrize("fn", [lo.local_tsi, lo.local_qsi])
def test_normalised_score_is_zero_for_unrelated_and_one_for_identical(fn):
    rng = np.random.default_rng(62)
    X = rng.normal(size=(120, 6))
    assert fn(X, rng.normal(size=X.shape), 8) == pytest.approx(0.0, abs=0.06)
    assert fn(X, 2.0 * X, 8) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("fn", "column", "extra"),
    [(lo.local_tsi, "tsi", {"null": "permutation"}), (lo.local_qsi, "qsi", {})],
)
def test_normalised_score_is_raw_rescaled(related, fn, column, extra):
    X, Y = related
    raw = fn(X, Y, 6, normalize=False)
    null, std = lo.permutation_null(fn, X, Y, 6, n_perm=4, seed=7)
    score, table = fn(X, Y, 6, n_perm=4, seed=7, return_per_anchor=True, **extra)
    assert score == pytest.approx((raw - null) / (1 - null))
    assert score == pytest.approx(table[column].mean())
    assert table.attrs["null"] == "permutation"
    assert [table.attrs[key] for key in ("raw", "null_mean", "null_std")] == pytest.approx([raw, null, std])


def test_permutation_null_rejects_bad_n_perm():
    with pytest.raises(ValueError, match="n_perm"):
        lo.permutation_null(lo.local_tsi, np.eye(5), np.eye(5), 2, n_perm=0)


# ---------------------------------------------------------------------------
# local_profile
# ---------------------------------------------------------------------------


def test_local_profile_rows_match_single_calls(related):
    X, Y = related
    prof = lo.local_profile(X, Y, ks=(5, 12), n_perm=3, seed=4)
    assert list(prof.index) == [5, 12]
    assert list(prof.columns) == ["k_value", "tsi", "qsi", "overlap"]
    for k in (5, 12):
        assert prof.loc[k, "tsi"] == pytest.approx(lo.local_tsi(X, Y, k, n_perm=3, seed=4))
        assert prof.loc[k, "qsi"] == pytest.approx(lo.local_qsi(X, Y, k, n_perm=3, seed=4))
        _, overlap = lo.knn_union(X, Y, k)
        assert prof.loc[k, "overlap"] == pytest.approx((overlap / k).mean())


def test_local_profile_global_row(related):
    X, Y = related
    prof = lo.local_profile(X, Y, ks=("global",), n_perm=3, seed=4)
    n = len(X)
    assert prof.loc["global", "k_value"] == n - 1
    assert prof.loc["global", "overlap"] == pytest.approx(1.0)
    # the one-anchor shortcut gives the same value as all anchors
    assert prof.loc["global", "qsi"] == pytest.approx(lo.local_qsi(X, Y, n - 1, n_perm=3, seed=4), abs=1e-12)
    assert prof.loc["global", "tsi"] == pytest.approx(lo.local_tsi(X, Y, n - 1, n_perm=3, seed=4))


def test_local_profile_qsi_switch_and_small_k(related):
    X, Y = related
    prof = lo.local_profile(X, Y, ks=(2, 6), n_perm=2, qsi=False)
    assert prof["qsi"].isna().all()
    prof = lo.local_profile(X, Y, ks=(2,), n_perm=2)
    assert np.isnan(prof.loc[2, "qsi"])  # QSI needs k >= 3


def test_local_profile_rejects_bad_k():
    with pytest.raises(ValueError, match="ks entries"):
        lo.local_profile(np.eye(5), np.eye(5), ks=("local",))


# ---------------------------------------------------------------------------
# analytic_tsi_null
# ---------------------------------------------------------------------------


def _exact_null_by_enumeration(n, k):
    """Average local TSI of one anchor over every ordering of Y, with X's ordering fixed.

    Ranks stand in for distances (only orderings matter). By symmetry, fixing X's
    ordering loses nothing, so this is the exact expectation under the null.
    """
    from itertools import permutations

    m = n - 1
    dx = np.arange(1.0, m + 1)  # point j has X-rank j
    nx = set(range(k))
    total = 0.0
    count = 0
    for perm in permutations(range(m)):
        dy = np.array(perm, dtype=float) + 1.0
        ny = set(np.argsort(dy)[:k])
        u = sorted(nx | ny)
        total += _brute_anchor_tsi(dx[u], dy[u])
        count += 1
    return total / count


@pytest.mark.parametrize(("n", "k"), [(5, 2), (6, 2), (6, 3), (8, 3), (8, 5)])
def test_analytic_null_equals_exact_enumeration(n, k):
    assert lo.analytic_tsi_null(n, k) == pytest.approx(_exact_null_by_enumeration(n, k), abs=1e-12)


def test_analytic_null_limits():
    assert lo.analytic_tsi_null(50, 49) == pytest.approx(0.5)  # global
    for k in (2, 10, 40):  # n -> inf: no overlap
        assert lo.analytic_tsi_null(10**7, k) == pytest.approx((k - 1) / (2 * (2 * k - 1)), abs=1e-4)


def test_analytic_null_matches_permutation_null():
    rng = np.random.default_rng(70)
    X, Y = rng.normal(size=(150, 5)), rng.normal(size=(150, 3))
    perm_mean, perm_std = lo.permutation_null(lo.local_tsi, X, Y, 12, n_perm=20)
    assert lo.analytic_tsi_null(150, 12) == pytest.approx(perm_mean, abs=4 * perm_std / np.sqrt(20) + 1e-3)


def test_local_tsi_default_uses_analytic_null(related):
    X, Y = related
    raw = lo.local_tsi(X, Y, 6, normalize=False)
    null = lo.analytic_tsi_null(len(X), 6)
    score, table = lo.local_tsi(X, Y, 6, return_per_anchor=True)
    assert score == pytest.approx((raw - null) / (1 - null))
    assert table.attrs["null"] == "analytic"
    assert table.attrs["null_mean"] == pytest.approx(null)
    with pytest.raises(ValueError, match="null must be"):
        lo.local_tsi(X, Y, 6, null="bootstrap")


def test_analytic_null_rejects_bad_k():
    with pytest.raises(ValueError, match="k must be"):
        lo.analytic_tsi_null(10, 1)
    with pytest.raises(ValueError, match="k must be"):
        lo.analytic_tsi_null(10, 10)


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


@needs_reference
@pytest.mark.parametrize("k", [3, 8, 49])
def test_embpy_and_reference_backends_agree(related, k):
    X, Y = related
    for fn, extra in ((lo.local_tsi, {}), (lo.local_qsi, {"n_perm": 2})):
        ours = fn(X, Y, k, normalize=False, **extra)
        theirs = fn(X, Y, k, normalize=False, backend="reference", **extra)
        assert ours == pytest.approx(theirs, abs=1e-12)


@needs_reference
def test_backends_agree_with_ties_and_when_sampling():
    rng = np.random.default_rng(60)
    X, Y = rng.integers(0, 3, (30, 2)).astype(float), rng.integers(0, 3, (30, 2)).astype(float)
    for fn in (lo.local_tsi, lo.local_qsi):
        a = fn(X, Y, 6, normalize=False, metric="cityblock")
        b = fn(X, Y, 6, normalize=False, metric="cityblock", backend="reference")
        assert a == pytest.approx(b, abs=1e-12)
        a = fn(X, Y, 6, normalize=False, method="approx", n_samples=300, seed=1)
        b = fn(X, Y, 6, normalize=False, method="approx", n_samples=300, seed=1, backend="reference")
        assert a == b  # same draws, same predicate


def test_global_local_tsi_equals_embpy_tsi(related):
    from embpy.tl import tsi

    X, Y = related
    assert lo.local_tsi(X, Y, len(X) - 1, normalize=False) == pytest.approx(tsi(X, Y, method="exact"), abs=1e-12)


@pytest.mark.parametrize("fn", [lo.local_tsi, lo.local_qsi])
def test_rejects_unknown_backend(related, fn):
    X, Y = related
    with pytest.raises(ValueError, match="backend"):
        fn(X, Y, 5, normalize=False, backend="fast")


def test_auto_backend_prefers_the_reference_when_installed(related, monkeypatch):
    calls = []
    real = lo._agreement

    def spy(a, b, backend):
        calls.append(backend)
        return real(a, b, "embpy")

    monkeypatch.setattr(lo, "_agreement", spy)
    X, Y = related
    monkeypatch.setattr(lo, "reference_available", lambda: True)
    lo.local_tsi(X, Y, 4, normalize=False)
    assert set(calls) == {"reference"}
    calls.clear()
    monkeypatch.setattr(lo, "reference_available", lambda: False)
    lo.local_tsi(X, Y, 4, normalize=False)
    assert set(calls) == {"embpy"}
