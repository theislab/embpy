"""Unimodal / late / early fusion networks and the U, R, S decomposition."""

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.exceptions import NotFittedError  # noqa: E402

from embpy.io.result import EmbeddingProvenance, EmbeddingResult  # noqa: E402
from embpy.tl.benchmark import benchmark_fusion  # noqa: E402
from embpy.tl.fusion import EarlyFusion, FusionConfig, LateFusion  # noqa: E402
from embpy.tl.fusion.neural._multimodal import (  # noqa: E402
    EarlyFusionNetwork,
    LateFusionNetwork,
    ModalityEncoders,
    train_network,
)

# ---------------------------------------------------------------------------
# ModalityEncoders
# ---------------------------------------------------------------------------


def test_encoders_output_shapes():
    enc = ModalityEncoders([5, 3], hidden_dim=8, n_layers=2)
    out = enc([torch.randn(4, 5), torch.randn(4, 3)])
    assert [tuple(o.shape) for o in out] == [(4, 8), (4, 8)]


def test_encoders_share_no_parameters():
    enc = ModalityEncoders([6, 6], hidden_dim=8)  # equal widths: sharing would be possible
    first = {id(p) for p in enc.encoders[0].parameters()}
    second = {id(p) for p in enc.encoders[1].parameters()}
    assert first and second and not first & second


def test_each_encoder_sees_only_its_modality():
    torch.manual_seed(0)
    enc = ModalityEncoders([5, 3], hidden_dim=8)
    a, b = torch.randn(4, 5), torch.randn(4, 3)
    before = enc([a, b])
    after = enc([a, torch.randn(4, 3)])  # change modality 1 only
    assert torch.equal(before[0], after[0])
    assert not torch.equal(before[1], after[1])


def test_encoder_depth():
    enc = ModalityEncoders([5], hidden_dim=8, n_layers=3)
    linears = [m for m in enc.encoders[0] if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [(5, 8), (8, 8), (8, 8)]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"widths": [], "hidden_dim": 8}, "widths"),
        ({"widths": [0], "hidden_dim": 8}, "widths"),
        ({"widths": [3], "hidden_dim": 0}, "positive"),
        ({"widths": [3], "hidden_dim": 8, "n_layers": 0}, "positive"),
    ],
)
def test_encoders_reject_bad_construction(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ModalityEncoders(**kwargs)


def test_encoders_reject_bad_input():
    enc = ModalityEncoders([5, 3], hidden_dim=8)
    with pytest.raises(ValueError, match="Expected 2"):
        enc([torch.randn(4, 5)])
    with pytest.raises(ValueError, match="Modality 1"):
        enc([torch.randn(4, 5), torch.randn(4, 4)])


# ---------------------------------------------------------------------------
# LateFusionNetwork
# ---------------------------------------------------------------------------


@pytest.fixture
def late():
    torch.manual_seed(1)
    return LateFusionNetwork([5, 3], hidden_dim=8, n_components=4, target_dim=2)


def test_late_shapes(late):
    a, b = torch.randn(6, 5), torch.randn(6, 3)
    features, weights = late.encode([a, b])
    assert tuple(features.shape) == (6, 8) and weights is None
    assert tuple(late([a, b]).shape) == (6, 2)


def test_late_is_strictly_additive(late):
    """f(a,b) + f(a',b') == f(a,b') + f(a',b): no term depends on both modalities."""
    a, a2 = torch.randn(6, 5), torch.randn(6, 5)
    b, b2 = torch.randn(6, 3), torch.randn(6, 3)
    with torch.no_grad():
        lhs = late([a, b]) + late([a2, b2])
        rhs = late([a, b2]) + late([a2, b])
    torch.testing.assert_close(lhs, rhs)


def test_late_contributions_sum_to_prediction(late):
    a, b = torch.randn(6, 5), torch.randn(6, 3)
    with torch.no_grad():
        parts = late.contributions([a, b])
        assert tuple(parts.shape) == (2, 6, 2)
        torch.testing.assert_close(parts.sum(0) + late.head.bias, late([a, b]))
        # modality 0's term ignores modality 1's input
        torch.testing.assert_close(parts[0], late.contributions([a, torch.randn(6, 3)])[0])


def test_late_with_one_modality_is_unimodal():
    torch.manual_seed(2)
    uni = LateFusionNetwork([5], hidden_dim=8, n_components=4, target_dim=1)
    assert tuple(uni([torch.randn(3, 5)]).shape) == (3, 1)
    assert len(uni.encoders.encoders) == 1


def test_late_can_fit_an_additive_target_but_not_an_interaction():
    """On held-out data: y = a + b is fitted, y = a * b is not (no better than the mean).

    Scored on new samples because in-sample an additive model can overfit the
    noise of a * b (train R^2 ~0.3 here, held-out below 0).
    """
    torch.manual_seed(3)
    a, b = torch.randn(512, 1), torch.randn(512, 1)
    a_test, b_test = torch.randn(4096, 1), torch.randn(4096, 1)

    def held_out_r2(target):
        y, y_test = target(a, b), target(a_test, b_test)
        net = LateFusionNetwork([1, 1], hidden_dim=32, n_components=16, target_dim=1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        for _ in range(400):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net([a, b]), y).backward()
            opt.step()
        with torch.no_grad():
            return 1 - torch.nn.functional.mse_loss(net([a_test, b_test]), y_test).item() / y_test.var().item()

    assert held_out_r2(lambda a, b: a + b) > 0.95
    assert held_out_r2(lambda a, b: a * b) < 0.05


def test_late_rejects_bad_sizes():
    with pytest.raises(ValueError, match="positive"):
        LateFusionNetwork([5], hidden_dim=8, n_components=0, target_dim=1)


# ---------------------------------------------------------------------------
# EarlyFusionNetwork
# ---------------------------------------------------------------------------


def _train_held_out_r2(make_net, target, steps=600, lr=3e-3):
    torch.manual_seed(4)
    a, b = torch.randn(1024, 1), torch.randn(1024, 1)
    a_test, b_test = torch.randn(4096, 1), torch.randn(4096, 1)
    y, y_test = target(a, b), target(a_test, b_test)
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.mse_loss(net([a, b]), y).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return 1 - torch.nn.functional.mse_loss(net([a_test, b_test]), y_test).item() / y_test.var().item()


@pytest.fixture
def early():
    torch.manual_seed(5)
    return EarlyFusionNetwork([5, 3], hidden_dim=8, n_components=4, target_dim=2)


def test_early_shapes(early):
    a, b = torch.randn(6, 5), torch.randn(6, 3)
    features, weights = early.encode([a, b])
    assert tuple(features.shape) == (6, 8) and weights is None  # M * n_components, as late
    assert tuple(early([a, b]).shape) == (6, 2)


def test_early_is_not_additive(early):
    """The identity that holds for late fusion fails: modalities interact."""
    a, a2 = torch.randn(6, 5), torch.randn(6, 5)
    b, b2 = torch.randn(6, 3), torch.randn(6, 3)
    with torch.no_grad():
        gap = (early([a, b]) + early([a2, b2]) - early([a, b2]) - early([a2, b])).abs().max()
    assert gap > 1e-4


def test_late_is_nested_in_early(late):
    """Early with zero cross-modal blocks reproduces late fusion exactly."""
    nested = EarlyFusionNetwork.from_late(late)
    a, b = torch.randn(6, 5), torch.randn(6, 3)
    with torch.no_grad():
        torch.testing.assert_close(nested([a, b]), late([a, b]))
        torch.testing.assert_close(nested.encode([a, b])[0], late.encode([a, b])[0])


def _n_parameters(net):
    return sum(p.numel() for p in net.parameters())


def test_early_extra_parameters_are_exactly_the_cross_modal_blocks():
    widths, hidden, comps = [5, 3], 8, 4
    late = LateFusionNetwork(widths, hidden, comps, target_dim=2)
    early = EarlyFusionNetwork(widths, hidden, comps, target_dim=2)
    m = len(widths)
    assert _n_parameters(early) - _n_parameters(late) == m * (m - 1) * hidden * comps


def test_early_with_one_modality_equals_late_size():
    late = LateFusionNetwork([5], 8, 4, target_dim=1)
    early = EarlyFusionNetwork([5], 8, 4, target_dim=1)
    assert _n_parameters(early) == _n_parameters(late)


def test_early_fits_an_interaction_that_late_cannot():
    """Held-out R^2 on y = a * b: early fusion learns it, late fusion cannot."""

    def early_net():
        return EarlyFusionNetwork([1, 1], hidden_dim=32, n_components=16, target_dim=1)

    def late_net():
        return LateFusionNetwork([1, 1], hidden_dim=32, n_components=16, target_dim=1)

    def product(a, b):
        return a * b

    assert _train_held_out_r2(early_net, product) > 0.8
    assert _train_held_out_r2(late_net, product) < 0.05


def test_early_rejects_bad_sizes():
    with pytest.raises(ValueError, match="positive"):
        EarlyFusionNetwork([5], hidden_dim=8, n_components=0, target_dim=1)


# ---------------------------------------------------------------------------
# train_network
# ---------------------------------------------------------------------------


@pytest.fixture
def data():
    rng = np.random.default_rng(8)
    a, b = rng.normal(size=(200, 3)), rng.normal(size=(200, 2))
    return [a, b], a[:, :1] + b[:, :1] * a[:, 1:2]


def _late():
    return LateFusionNetwork([3, 2], hidden_dim=8, n_components=4, target_dim=1)


def _weights(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def test_train_is_reproducible_and_seed_dependent(data):
    blocks, y = data
    net1, curve1 = train_network(_late, blocks, y, epochs=5, seed=3)
    net2, curve2 = train_network(_late, blocks, y, epochs=5, seed=3)
    assert len(curve1["validation"]) == 5
    net3, _ = train_network(_late, blocks, y, epochs=5, seed=4)
    assert torch.equal(_weights(net1), _weights(net2)) and curve1 == curve2
    assert not torch.equal(_weights(net1), _weights(net3))


def test_train_restores_the_callers_random_state(data):
    blocks, y = data
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    train_network(_late, blocks, y, epochs=2)
    torch.testing.assert_close(torch.rand(3), expected)


def test_train_reduces_the_loss_and_returns_eval_cpu(data):
    blocks, y = data
    net, history = train_network(_late, blocks, y, epochs=40, learning_rate=1e-2, validation_fraction=0)
    curve = history["train"]
    assert len(curve) == 40 and curve[-1] < 0.5 * curve[0]
    assert history["validation"] == [] and history["best_epoch"] == 40
    assert not net.training
    assert all(p.device.type == "cpu" for p in net.parameters())


def test_train_weight_decay_shrinks_weights(data):
    blocks, y = data
    small, _ = train_network(_late, blocks, y, epochs=30, weight_decay=0.0, validation_fraction=0)
    large, _ = train_network(_late, blocks, y, epochs=30, weight_decay=1.0, validation_fraction=0)
    assert _weights(large).norm() < _weights(small).norm()


def test_train_accepts_1d_target_and_early_network(data):
    blocks, y = data

    def early():
        return EarlyFusionNetwork([3, 2], hidden_dim=8, n_components=4, target_dim=1)

    net, history = train_network(early, blocks, y[:, 0], epochs=3, validation_fraction=0)
    assert isinstance(net, EarlyFusionNetwork) and len(history["train"]) == 3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 1.5}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"weight_decay": -1.0}, "weight_decay"),
        ({"patience": 0}, "patience"),
        ({"validation_fraction": 1.0}, "validation_fraction"),
        ({"validation_fraction": 0.001}, "validation_fraction"),
    ],
)
def test_train_rejects_bad_settings(data, kwargs, match):
    blocks, y = data
    with pytest.raises(ValueError, match=match):
        train_network(_late, blocks, y, **kwargs)


def test_early_stopping_keeps_the_best_validation_epoch(data):
    blocks, y = data
    # A large, fast-learning network on 200 noisy rows overfits, so it stops early.
    noisy = y + np.random.default_rng(0).normal(scale=2.0, size=y.shape)

    def big():
        return LateFusionNetwork([3, 2], hidden_dim=128, n_components=32, target_dim=1)

    net, history = train_network(big, blocks, noisy, epochs=300, learning_rate=1e-2, patience=5)
    validation = history["validation"]
    best = history["best_epoch"]
    assert len(validation) < 300
    assert len(validation) == best + 5
    assert validation[best - 1] == min(validation)
    # The returned weights are the best epoch's: recompute its validation loss.
    rows = np.sort(np.random.default_rng(0).permutation(200)[:20])
    with torch.no_grad():
        pred = net([torch.from_numpy(b[rows].astype(np.float32)) for b in blocks])
    loss = torch.nn.functional.mse_loss(pred, torch.from_numpy(noisy[rows].astype(np.float32)))
    assert float(loss) == pytest.approx(validation[best - 1], rel=1e-5)


def test_train_rejects_bad_data(data):
    blocks, y = data
    with pytest.raises(ValueError, match="one row per target"):
        train_network(_late, [blocks[0][:10], blocks[1]], y)
    with pytest.raises(ValueError, match="finite"):
        train_network(_late, blocks, np.full_like(y, np.nan))


# ---------------------------------------------------------------------------
# LateFusion (operator)
# ---------------------------------------------------------------------------


def _view(matrix, ids, name):
    return EmbeddingResult(matrix, tuple(ids), "sample", "test", EmbeddingProvenance(name))


@pytest.fixture
def views_and_target():
    rng = np.random.default_rng(9)
    n = 160
    ids = [f"e{i}" for i in range(n)]
    a, b = rng.normal(size=(n, 4)), rng.normal(size=(n, 3))
    y = pd.Series(2 * a[:, 0] - b[:, 1] + 0.1 * rng.normal(size=n), index=ids)
    return {"mol": _view(a, ids, "mol"), "target": _view(b, ids, "target")}, y


FAST = {"n_components": 4, "hidden_dim": 16, "epochs": 30, "learning_rate": 1e-2, "batch_size": 32}


def test_late_fusion_fit_transform(views_and_target):
    views, y = views_and_target
    op = LateFusion(**FAST).fit(views, y)
    out = op.transform(views)
    assert out.matrix.shape == (160, 8)  # 2 modalities x 4 components
    assert tuple(out.entity_ids) == tuple(views["mol"].entity_ids)
    assert out.provenance.extra["fusion"]["operator"] == "LateFusion"
    assert out.provenance.extra["fusion"]["fusion"] == "late"


def test_late_fusion_features_equal_the_network_encoding(views_and_target):
    views, y = views_and_target
    op = LateFusion(**FAST).fit(views, y)
    # Default normalization is "none": the network encodes the raw embeddings.
    blocks = [torch.from_numpy(np.asarray(v.matrix, dtype=np.float32)) for v in views.values()]
    with torch.no_grad():
        expected = op.network_.encode(blocks)[0].numpy()
    np.testing.assert_allclose(op.transform(views).matrix, expected, rtol=1e-5, atol=1e-5)


def test_late_fusion_predicts_an_additive_target(views_and_target):
    views, y = views_and_target
    op = LateFusion(**{**FAST, "epochs": 80}).fit(views, y)
    prediction = op.predict(views)
    assert prediction.shape == (160,)
    assert np.corrcoef(prediction, y.to_numpy())[0, 1] > 0.95


def test_late_fusion_one_view_is_unimodal(views_and_target):
    views, y = views_and_target
    op = LateFusion(**FAST).fit({"mol": views["mol"]}, y)
    assert op.transform({"mol": views["mol"]}).matrix.shape == (160, 4)
    assert len(op.network_.encoders.encoders) == 1


def test_late_fusion_is_reproducible_and_clonable(views_and_target):
    views, y = views_and_target
    first = LateFusion(**FAST).fit(views, y).transform(views).matrix
    second = clone(LateFusion(**FAST)).fit(views, y).transform(views).matrix
    np.testing.assert_array_equal(first, second)


def test_late_fusion_indexed_target_is_aligned_by_id(views_and_target):
    views, y = views_and_target
    shuffled = y.sample(frac=1.0, random_state=0)
    a = LateFusion(**FAST).fit(views, y).transform(views).matrix
    b = LateFusion(**FAST).fit(views, shuffled).transform(views).matrix
    np.testing.assert_array_equal(a, b)


def test_late_fusion_target_scaling_uses_training_rows_only(views_and_target):
    views, y = views_and_target
    op = LateFusion(**FAST).fit(views, y)
    np.testing.assert_allclose(op.target_mean_, [y.mean()])
    np.testing.assert_allclose(op.target_scale_, [y.std(ddof=0)])


def test_late_fusion_errors(views_and_target):
    views, y = views_and_target
    with pytest.raises(ValueError, match="supervised"):
        LateFusion(**FAST).fit(views)
    with pytest.raises(ValueError, match="n_components"):
        LateFusion(**{**FAST, "n_components": 0}).fit(views, y)
    with pytest.raises(NotFittedError):
        LateFusion().transform(views)


def test_late_fusion_runs_inside_benchmark_fusion(views_and_target):
    views, y = views_and_target
    result = benchmark_fusion(
        views,
        y,
        fusions={
            "late": LateFusion(**FAST),
            "uni:mol": FusionConfig(LateFusion(**FAST), views=["mol"]),
        },
        cv=2,
        tune=False,
    )
    assert set(result.scores["configuration"]) == {"late", "uni:mol"}
    assert result.scores["supervised_fusion"].all()
    late_r2 = result.scores.query("configuration == 'late'")["r2"].mean()
    uni_r2 = result.scores.query("configuration == 'uni:mol'")["r2"].mean()
    assert late_r2 > uni_r2  # the target needs both modalities


# ---------------------------------------------------------------------------
# EarlyFusion (operator)
# ---------------------------------------------------------------------------


@pytest.fixture
def interaction_views():
    """y = a_0 * b_0 + noise: only usable when the modalities are combined."""
    rng = np.random.default_rng(10)
    n = 400
    ids = [f"e{i}" for i in range(n)]
    a, b = rng.normal(size=(n, 3)), rng.normal(size=(n, 2))
    y = pd.Series(a[:, 0] * b[:, 0] + 0.1 * rng.normal(size=n), index=ids)
    return {"mol": _view(a, ids, "mol"), "target": _view(b, ids, "target")}, y


def test_early_fusion_fit_transform(views_and_target):
    views, y = views_and_target
    op = EarlyFusion(**FAST).fit(views, y)
    out = op.transform(views)
    assert out.matrix.shape == (160, 8)  # same width as LateFusion
    assert out.provenance.extra["fusion"]["fusion"] == "early"
    assert op.predict(views).shape == (160,)


def test_early_fusion_one_view_equals_late_fusion_one_view(views_and_target):
    views, y = views_and_target
    one = {"mol": views["mol"]}
    early = EarlyFusion(**FAST).fit(one, y).transform(one).matrix
    late = LateFusion(**FAST).fit(one, y).transform(one).matrix
    np.testing.assert_array_equal(early, late)


def test_early_fusion_has_only_the_cross_modal_parameters_extra(views_and_target):
    views, y = views_and_target
    early = EarlyFusion(**FAST).fit(views, y)
    late = LateFusion(**FAST).fit(views, y)
    m, hidden, comps = 2, FAST["hidden_dim"], FAST["n_components"]
    assert early.n_trainable_parameters_ - late.n_trainable_parameters_ == m * (m - 1) * hidden * comps


def test_early_beats_late_on_an_interaction_inside_benchmark_fusion(interaction_views):
    views, y = interaction_views
    settings = {**FAST, "n_components": 8, "hidden_dim": 32, "epochs": 150}
    result = benchmark_fusion(
        views,
        y,
        fusions={"early": EarlyFusion(**settings), "late": LateFusion(**settings)},
        cv=2,
        tune=False,
    )
    r2 = result.scores.groupby("configuration")["r2"].mean()
    assert r2["late"] < 0.1
    assert r2["early"] > r2["late"] + 0.5
