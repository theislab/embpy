"""Unimodal / late / early fusion networks and the U, R, S decomposition."""

import pytest

torch = pytest.importorskip("torch")

from embpy.tl.fusion.neural._multimodal import ModalityEncoders  # noqa: E402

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
