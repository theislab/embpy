"""Unimodal / late / early fusion networks and the U, R, S decomposition."""

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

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
    net, curve = train_network(_late, blocks, y, epochs=40, learning_rate=1e-2)
    assert len(curve) == 40 and curve[-1] < 0.5 * curve[0]
    assert not net.training
    assert all(p.device.type == "cpu" for p in net.parameters())


def test_train_weight_decay_shrinks_weights(data):
    blocks, y = data
    small, _ = train_network(_late, blocks, y, epochs=30, weight_decay=0.0)
    large, _ = train_network(_late, blocks, y, epochs=30, weight_decay=1.0)
    assert _weights(large).norm() < _weights(small).norm()


def test_train_accepts_1d_target_and_early_network(data):
    blocks, y = data

    def early():
        return EarlyFusionNetwork([3, 2], hidden_dim=8, n_components=4, target_dim=1)

    net, curve = train_network(early, blocks, y[:, 0], epochs=3)
    assert isinstance(net, EarlyFusionNetwork) and len(curve) == 3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 1.5}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"weight_decay": -1.0}, "weight_decay"),
    ],
)
def test_train_rejects_bad_settings(data, kwargs, match):
    blocks, y = data
    with pytest.raises(ValueError, match=match):
        train_network(_late, blocks, y, **kwargs)


def test_train_rejects_bad_data(data):
    blocks, y = data
    with pytest.raises(ValueError, match="one row per target"):
        train_network(_late, [blocks[0][:10], blocks[1]], y)
    with pytest.raises(ValueError, match="finite"):
        train_network(_late, blocks, np.full_like(y, np.nan))
