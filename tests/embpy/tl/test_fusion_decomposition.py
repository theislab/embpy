"""U / R / S decomposition helpers."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

from embpy.tl.fusion.decomposition import synthetic_pid_views

# ---------------------------------------------------------------------------
# synthetic_pid_views
# ---------------------------------------------------------------------------


def _held_out_r2(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)
    prediction = LinearRegression().fit(X_train, y_train).predict(X_test)
    return 1 - np.mean((y_test - prediction) ** 2) / np.var(y_test)


def _poly(X):
    return PolynomialFeatures(2, include_bias=False).fit_transform(X)


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_pid_views(
        40_000, unique={"mol": 1.0, "target": 0.5}, redundant=1.5, synergy=1.0, noise=1.0, seed=0
    )


def test_synthetic_shapes_and_ids(synthetic):
    views, y, _ = synthetic
    assert set(views) == {"mol", "target"}
    assert all(v.matrix.shape == (40_000, 3) for v in views.values())
    assert list(y.index) == list(views["mol"].entity_ids) == list(views["target"].entity_ids)


def test_synthetic_truth_fractions(synthetic):
    _, y, truth = synthetic
    assert truth["U"] == pytest.approx({"mol": 0.2, "target": 0.1})
    assert truth["R"] == pytest.approx(0.3)
    assert truth["S"] == pytest.approx(0.2)
    assert truth["noise"] == pytest.approx(0.2)
    assert y.var() == pytest.approx(5.0, rel=0.03)  # sum of the variances


def test_synthetic_oracles_recover_each_term(synthetic):
    """Oracle models reach exactly the stated ceilings (in R^2 units)."""
    views, y, truth = synthetic
    a, b = views["mol"].matrix, views["target"].matrix
    y = y.to_numpy()
    tol = 0.02
    # unimodal: U_i + R -- even with nonlinear (quadratic) features of one modality
    assert _held_out_r2(_poly(a), y) == pytest.approx(truth["U"]["mol"] + truth["R"], abs=tol)
    assert _held_out_r2(_poly(b), y) == pytest.approx(truth["U"]["target"] + truth["R"], abs=tol)
    # additive (late): sum U_i + R
    additive = np.column_stack([_poly(a), _poly(b)])
    assert _held_out_r2(additive, y) == pytest.approx(sum(truth["U"].values()) + truth["R"], abs=tol)
    # with cross-modal products (early): everything but the noise
    assert _held_out_r2(_poly(np.column_stack([a, b])), y) == pytest.approx(1 - truth["noise"], abs=tol)


def test_synthetic_three_modalities_and_distractors():
    views, y, truth = synthetic_pid_views(
        1000, unique={"a": 1.0, "b": 1.0, "c": 1.0}, redundant=1.0, synergy=1.0, n_distractors=4, seed=1
    )
    assert all(v.matrix.shape == (1000, 7) for v in views.values())
    assert sum(truth["U"].values()) + truth["R"] + truth["S"] + truth["noise"] == pytest.approx(1.0)


def test_synthetic_modalities_share_exactly_one_direction(synthetic):
    """Only Z_R is shared: one canonical correlation ~1, the others ~0, even though
    the rotation hides it from every individual feature."""
    views, _, _ = synthetic
    a, b = (views[k].matrix - views[k].matrix.mean(axis=0) for k in ("mol", "target"))
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    canonical = np.linalg.svd(qa.T @ qb, compute_uv=False)
    assert canonical[0] == pytest.approx(1.0, abs=1e-6)
    assert canonical[1:].max() < 0.05
    feature_corr = np.abs(np.corrcoef(a.T, b.T)[:3, 3:])
    assert feature_corr.max() < 0.99  # no single feature carries Z_R alone


def test_synthetic_is_reproducible():
    first = synthetic_pid_views(50, unique={"a": 1.0, "b": 1.0}, redundant=1.0, synergy=1.0, seed=3)
    second = synthetic_pid_views(50, unique={"a": 1.0, "b": 1.0}, redundant=1.0, synergy=1.0, seed=3)
    np.testing.assert_array_equal(first[0]["a"].matrix, second[0]["a"].matrix)
    np.testing.assert_array_equal(first[1].to_numpy(), second[1].to_numpy())


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"unique": {"a": 1.0}}, "at least two"),
        ({"redundant": -1.0}, "nonnegative"),
        ({"noise": 0.0}, "noise positive"),
        ({"n": 1}, "n must"),
        ({"n_distractors": -1}, "n_distractors"),
    ],
)
def test_synthetic_rejects_bad_input(kwargs, match):
    base = {"n": 100, "unique": {"a": 1.0, "b": 1.0}, "redundant": 1.0, "synergy": 1.0}
    with pytest.raises(ValueError, match=match):
        synthetic_pid_views(**{**base, **kwargs})
