"""Unimodal / late / early fusion networks and the U, R, S decomposition."""

import pytest

torch = pytest.importorskip("torch")

from embpy.tl.fusion.neural._multimodal import LateFusionNetwork, ModalityEncoders  # noqa: E402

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
