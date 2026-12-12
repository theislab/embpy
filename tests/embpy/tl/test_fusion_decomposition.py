"""U / R / S decomposition helpers."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

from embpy.tl.fusion import EarlyFusion, FusionConfig, LateFusion
from embpy.tl.fusion.decomposition import (
    decompose_benchmark,
    decompose_terms,
    multimodal_configs,
    synthetic_pid_views,
)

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


# ---------------------------------------------------------------------------
# decompose_terms
# ---------------------------------------------------------------------------

UNI2 = {"mol": "uni:mol", "target": "uni:target"}


def _scores_from(truth):
    """The scores an ideal model of each kind would reach, given the true terms."""
    r, u, s = truth["R"], truth["U"], truth["S"]
    scores = {f"uni:{k}": u[k] + r for k in u}
    scores["late"] = sum(u.values()) + r
    scores["early"] = sum(u.values()) + r + s
    return scores


@pytest.mark.parametrize(
    "truth",
    [
        {"U": {"mol": 0.2, "target": 0.1}, "R": 0.3, "S": 0.2},
        {"U": {"mol": 0.0, "target": 0.0}, "R": 0.6, "S": 0.0},  # pure redundancy
        {"U": {"mol": 0.3, "target": 0.3}, "R": 0.0, "S": 0.0},  # pure unique
        {"U": {"mol": 0.0, "target": 0.0}, "R": 0.0, "S": 0.7},  # pure synergy
    ],
)
def test_decompose_recovers_the_true_terms(truth):
    terms = decompose_terms(_scores_from(truth), unimodal=UNI2, late="late", early="early")
    assert terms["U"] == pytest.approx(truth["U"])
    assert terms["R"] == pytest.approx(truth["R"])
    assert terms["S"] == pytest.approx(truth["S"])


def test_decompose_two_modality_formulas():
    scores = {"uni:mol": 0.5, "uni:target": 0.4, "late": 0.7, "early": 0.9}
    terms = decompose_terms(scores, unimodal=UNI2, late="late", early="early")
    assert terms["R"] == pytest.approx(0.5 + 0.4 - 0.7)
    assert terms["U"]["mol"] == pytest.approx(0.7 - 0.4)
    assert terms["U"]["target"] == pytest.approx(0.7 - 0.5)
    assert terms["S"] == pytest.approx(0.9 - 0.7)


def test_decompose_three_modalities():
    truth = {"U": {"a": 0.1, "b": 0.2, "c": 0.05}, "R": 0.15, "S": 0.1}
    uni = {k: f"uni:{k}" for k in truth["U"]}
    terms = decompose_terms(_scores_from(truth), unimodal=uni, late="late", early="early")
    assert terms["U"] == pytest.approx(truth["U"])
    assert terms["R"] == pytest.approx(truth["R"])
    assert terms["S"] == pytest.approx(truth["S"])


def test_decompose_terms_add_up_to_early():
    scores = {"uni:mol": 0.31, "uni:target": 0.12, "late": 0.37, "early": 0.55}
    terms = decompose_terms(scores, unimodal=UNI2, late="late", early="early")
    assert sum(terms["U"].values()) + terms["R"] + terms["S"] == pytest.approx(terms["total"])
    assert terms["total"] == pytest.approx(0.55)


def test_decompose_floors_negative_scores():
    """The overfitting example from the interaction benchmark."""
    scores = {"uni:mol": -0.461, "uni:target": -0.620, "late": -0.861, "early": 0.920}
    floored = decompose_terms(scores, unimodal=UNI2, late="late", early="early")
    assert floored["U"] == pytest.approx({"mol": 0.0, "target": 0.0})
    assert floored["R"] == pytest.approx(0.0)
    assert floored["S"] == pytest.approx(0.920)
    assert floored["raw_scores"]["late"] == pytest.approx(-0.861)
    assert floored["scores"]["late"] == 0.0

    raw = decompose_terms(scores, unimodal=UNI2, late="late", early="early", floor=False)
    assert raw["S"] == pytest.approx(1.781)  # what flooring prevents
    assert raw["R"] == pytest.approx(-0.22)


def test_decompose_does_not_clip_terms():
    """A late model scoring below a unimodal one gives a negative U, reported as is."""
    scores = {"uni:mol": 0.5, "uni:target": 0.1, "late": 0.45, "early": 0.5}
    terms = decompose_terms(scores, unimodal=UNI2, late="late", early="early")
    assert terms["U"]["target"] == pytest.approx(-0.05)


def test_decompose_errors():
    scores = {"uni:mol": 0.5, "uni:target": 0.4, "late": 0.7, "early": 0.9}
    with pytest.raises(ValueError, match="at least two"):
        decompose_terms(scores, unimodal={"mol": "uni:mol"}, late="late", early="early")
    with pytest.raises(KeyError, match="early2"):
        decompose_terms(scores, unimodal=UNI2, late="late", early="early2")
    with pytest.raises(ValueError, match="finite"):
        decompose_terms({**scores, "late": float("nan")}, unimodal=UNI2, late="late", early="early")


# ---------------------------------------------------------------------------
# multimodal_configs
# ---------------------------------------------------------------------------


def test_configs_names_operators_and_views():
    configs = multimodal_configs(["mol", "target"], epochs=7)
    assert list(configs) == ["uni:mol", "uni:target", "late", "early"]
    assert all(isinstance(c, FusionConfig) for c in configs.values())
    assert [type(c.operator) for c in configs.values()] == [LateFusion, LateFusion, LateFusion, EarlyFusion]
    assert configs["uni:mol"].views == ["mol"]
    assert configs["uni:target"].views == ["target"]
    assert configs["late"].views == configs["early"].views == ["mol", "target"]


def test_configs_share_identical_settings_and_grid():
    configs = multimodal_configs(["a", "b", "c"], param_grid={"weight_decay": [1e-4, 1e-2]}, epochs=7, hidden_dim=16)
    params = [c.operator.get_params() for c in configs.values()]
    assert all(p == params[0] for p in params)
    assert params[0]["epochs"] == 7 and params[0]["hidden_dim"] == 16
    assert all(c.param_grid == {"weight_decay": [1e-4, 1e-2]} for c in configs.values())
    assert len({id(c.operator) for c in configs.values()}) == len(configs)  # no shared instances


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        (["mol"], {}, "at least two"),
        (["mol", "mol"], {}, "distinct"),
        (["mol", "target"], {"epoch": 5}, "Unknown settings"),
        (["mol", "target"], {"param_grid": {"lr": [1]}}, "param_grid"),
    ],
)
def test_configs_reject_bad_input(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        multimodal_configs(args, **kwargs)


# ---------------------------------------------------------------------------
# decompose_benchmark
# ---------------------------------------------------------------------------


class _Result:
    """Stand-in for FusionBenchmarkResult: only ``scores`` is read."""

    def __init__(self, scores):
        self.scores = scores


def _fake_result():
    rows = []
    fold_scores = [
        {"uni:mol": 0.5, "uni:target": 0.4, "late": 0.7, "early": 0.9},
        {"uni:mol": 0.4, "uni:target": 0.3, "late": 0.6, "early": 0.7},
        {"uni:mol": -0.1, "uni:target": 0.3, "late": 0.35, "early": 0.5},
    ]
    for fold, scores in enumerate(fold_scores):
        rows += [{"configuration": c, "seed": 0, "fold": fold, "r2": v, "pearson": 0.0} for c, v in scores.items()]
    return _Result(pd.DataFrame(rows)), fold_scores


def test_decompose_benchmark_per_fold_matches_decompose_terms():
    result, fold_scores = _fake_result()
    per_fold, _ = decompose_benchmark(result)
    assert list(per_fold.columns[:7]) == ["seed", "fold", "U:mol", "U:target", "R", "S", "total"]
    for fold, scores in enumerate(fold_scores):
        expected = decompose_terms(scores, unimodal=UNI2, late="late", early="early")
        row = per_fold.iloc[fold]
        assert row["R"] == pytest.approx(expected["R"])
        assert row["S"] == pytest.approx(expected["S"])
        assert row["U:mol"] == pytest.approx(expected["U"]["mol"])
        assert row["score:uni:mol"] == pytest.approx(expected["scores"]["uni:mol"])  # floored value used
    assert per_fold.iloc[2]["score:uni:mol"] == 0.0


def test_decompose_benchmark_summary():
    result, _ = _fake_result()
    per_fold, summary = decompose_benchmark(result)
    assert list(summary.index) == ["U:mol", "U:target", "R", "S", "total"]
    assert summary.loc["S", "mean"] == pytest.approx(per_fold["S"].mean())
    assert summary.loc["S", "sd"] == pytest.approx(per_fold["S"].std(ddof=1))
    assert (summary["n_folds"] == 3).all()


def test_decompose_benchmark_options_and_errors():
    result, _ = _fake_result()
    raw, _ = decompose_benchmark(result, floor=False)
    assert raw.iloc[2]["score:uni:mol"] == pytest.approx(-0.1)
    explicit, _ = decompose_benchmark(result, unimodal=UNI2)
    pd.testing.assert_frame_equal(explicit, decompose_benchmark(result)[0])
    with pytest.raises(KeyError, match="spearman"):
        decompose_benchmark(result, metric="spearman")


@pytest.mark.parametrize(
    ("kwargs", "tolerance"),
    [
        ({"unique": {"mol": 1.0, "target": 0.5}, "redundant": 1.5, "synergy": 1.0}, 0.05),  # all four terms
        ({"unique": {"mol": 1.0, "target": 1.0}, "redundant": 1.0, "synergy": 0.0}, 0.05),  # no synergy
    ],
)
def test_end_to_end_recovers_known_terms(kwargs, tolerance):
    """synthetic data -> multimodal_configs -> benchmark_fusion -> decompose_benchmark."""
    pytest.importorskip("torch")
    from embpy.tl.benchmark import benchmark_fusion

    views, y, truth = synthetic_pid_views(4000, noise=1.0, seed=0, **kwargs)
    configs = multimodal_configs(
        list(views), epochs=60, hidden_dim=32, n_components=8, learning_rate=3e-3, batch_size=64
    )
    result = benchmark_fusion(views, y, fusions=configs, include_single=False, cv=3, tune=False)
    _, summary = decompose_benchmark(result)
    mean = summary["mean"]
    assert mean["U:mol"] == pytest.approx(truth["U"]["mol"], abs=tolerance)
    assert mean["U:target"] == pytest.approx(truth["U"]["target"], abs=tolerance)
    assert mean["R"] == pytest.approx(truth["R"], abs=tolerance)
    assert mean["S"] == pytest.approx(truth["S"], abs=tolerance)
    if truth["S"] == 0:
        assert abs(mean["S"]) < 0.02  # early fusion's extra weights do not invent synergy
