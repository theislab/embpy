"""PyTorch modules for the unimodal / late / early fusion benchmark.

The three model families differ only in how modalities are combined, so that
differences between their scores measure information, not capacity:

* unimodal ``i`` -- the late-fusion model restricted to modality ``i``;
  captures ``U_i + R``.
* late fusion -- separate encoders, predictions *added*: no cross-modal
  interaction, so ``sum_i U_i + R``.
* early fusion -- the same encoders, plus modality tokens and attention between
  modalities: ``sum_i U_i + R + S``.

Imported only when a model is fitted, so torch stays optional.
"""

from collections.abc import Sequence

import torch
from torch import nn


class ModalityEncoders(nn.Module):
    """One independent MLP per modality, mapping each to a common width.

    Every modality gets its own weights -- nothing is shared -- so one modality
    cannot shape another's representation ("collide") before fusion. Each
    encoder is ``n_layers`` blocks of ``Linear -> GELU``; the first block maps
    the modality's input width to ``hidden_dim``, the rest are
    ``hidden_dim -> hidden_dim``.

    Parameters
    ----------
    widths
        Input width of each modality, in a fixed modality order.
    hidden_dim
        Common output width of every encoder.
    n_layers
        ``Linear -> GELU`` blocks per encoder, ``>= 1``.
    """

    def __init__(self, widths: Sequence[int], hidden_dim: int, n_layers: int = 2):
        super().__init__()
        widths = [int(w) for w in widths]
        if not widths or any(w < 1 for w in widths):
            raise ValueError("widths must be a nonempty sequence of positive input widths.")
        if hidden_dim < 1 or n_layers < 1:
            raise ValueError("hidden_dim and n_layers must be positive.")
        self.widths = widths
        self.hidden_dim = hidden_dim
        self.encoders = nn.ModuleList()
        for width in widths:
            layers: list[nn.Module] = []
            for depth in range(n_layers):
                layers += [nn.Linear(width if depth == 0 else hidden_dim, hidden_dim), nn.GELU()]
            self.encoders.append(nn.Sequential(*layers))

    def forward(self, blocks: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Encode each modality with its own encoder.

        Parameters
        ----------
        blocks
            One ``(batch, widths[i])`` tensor per modality, in the same order as
            ``widths``.

        Returns
        -------
        list of torch.Tensor
            One ``(batch, hidden_dim)`` tensor per modality.
        """
        if len(blocks) != len(self.encoders):
            raise ValueError(f"Expected {len(self.encoders)} modality blocks, got {len(blocks)}.")
        for i, (x, width) in enumerate(zip(blocks, self.widths, strict=True)):
            if x.ndim != 2 or x.shape[1] != width:
                raise ValueError(f"Modality {i} must have shape (batch, {width}), got {tuple(x.shape)}.")
        return [encoder(x) for encoder, x in zip(self.encoders, blocks, strict=True)]


class LateFusionNetwork(nn.Module):
    """Strictly additive fusion: ``f(x) = sum_i f_i(x_i)``, no cross-modal interaction.

    Each modality ``i`` is encoded on its own (:class:`ModalityEncoders`), then
    projected to ``z_i = GELU(W_i h_i)`` of width ``n_components``. The prediction
    is one linear head on the concatenation ``[z_1, ..., z_M]``, which equals
    ``sum_i A_i z_i + b``: a sum of per-modality terms, because ``z_i`` depends
    on ``x_i`` only. The model can therefore use each modality's unique and the
    shared information (``sum_i U_i + R``) but not synergy, which needs an
    interaction between modalities. With one modality it is the unimodal model
    (``U_i + R``) with exactly the same encoder.

    Parameters
    ----------
    widths, hidden_dim, n_layers
        Passed to :class:`ModalityEncoders`.
    n_components
        Width of each modality's representation ``z_i``.
    target_dim
        Number of regression targets.
    """

    def __init__(
        self,
        widths: Sequence[int],
        hidden_dim: int,
        n_components: int,
        target_dim: int,
        n_layers: int = 2,
    ):
        super().__init__()
        if n_components < 1 or target_dim < 1:
            raise ValueError("n_components and target_dim must be positive.")
        self.encoders = ModalityEncoders(widths, hidden_dim, n_layers)
        self.projections = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, n_components), nn.GELU()) for _ in self.encoders.widths]
        )
        self.head = nn.Linear(n_components * len(self.encoders.widths), target_dim)

    def encode(self, blocks: Sequence[torch.Tensor]) -> tuple[torch.Tensor, None]:
        """Concatenated per-modality representations ``[z_1, ..., z_M]``.

        Returns ``(features, None)``: features of shape
        ``(batch, M * n_components)``; there are no fusion weights to report.
        """
        hidden = self.encoders(blocks)
        return torch.cat([proj(h) for proj, h in zip(self.projections, hidden, strict=True)], dim=1), None

    def forward(self, blocks: Sequence[torch.Tensor]) -> torch.Tensor:
        """Prediction ``sum_i A_i z_i + b``, shape ``(batch, target_dim)``."""
        features, _ = self.encode(blocks)
        return self.head(features)

    def contributions(self, blocks: Sequence[torch.Tensor]) -> torch.Tensor:
        """Each modality's additive term ``A_i z_i``, shape ``(M, batch, target_dim)``.

        Summing over the first axis and adding ``head.bias`` gives the prediction.
        """
        features, _ = self.encode(blocks)
        width = features.shape[1] // len(self.encoders.widths)
        parts = features.split(width, dim=1)
        weights = self.head.weight.split(width, dim=1)
        return torch.stack([z @ w.T for z, w in zip(parts, weights, strict=True)])


class EarlyFusionNetwork(nn.Module):
    """Fusion with cross-modal interaction: late fusion with the cross-modal weights switched on.

    The modalities are encoded by the same separate encoders as in
    :class:`LateFusionNetwork`. Their outputs are concatenated,
    ``h = [h_1, ..., h_M]``, and go through one dense projection
    ``z = GELU(W h)`` of width ``M * n_components`` to a linear head.

    Late fusion's projection is the block-diagonal special case of ``W``: block
    ``(i, i)`` maps ``h_i`` to ``z_i`` and every off-diagonal block is zero. Here
    every block is free, so ``z = GELU(W_i1 h_1 + W_i2 h_2 + ...)`` mixes
    modalities before the nonlinearity, which creates interaction terms. Late
    fusion is nested inside this model (:meth:`from_late` with zero off-diagonal
    blocks reproduces it exactly); the only extra parameters are the cross-modal
    blocks. It can use ``sum_i U_i + R + S``.

    Parameters
    ----------
    widths, hidden_dim, n_layers
        Passed to :class:`ModalityEncoders`.
    n_components
        Width per modality of the representation; ``z`` has ``M * n_components``
        features, as in :class:`LateFusionNetwork`.
    target_dim
        Number of regression targets.
    """

    def __init__(
        self,
        widths: Sequence[int],
        hidden_dim: int,
        n_components: int,
        target_dim: int,
        n_layers: int = 2,
    ):
        super().__init__()
        if n_components < 1 or target_dim < 1:
            raise ValueError("n_components and target_dim must be positive.")
        self.encoders = ModalityEncoders(widths, hidden_dim, n_layers)
        n_modalities = len(self.encoders.widths)
        self.n_components = n_components
        self.projection = nn.Sequential(nn.Linear(n_modalities * hidden_dim, n_modalities * n_components), nn.GELU())
        self.head = nn.Linear(n_modalities * n_components, target_dim)

    def encode(self, blocks: Sequence[torch.Tensor]) -> tuple[torch.Tensor, None]:
        """Joint representation ``z = GELU(W [h_1, ..., h_M])``, ``(batch, M * n_components)``."""
        return self.projection(torch.cat(self.encoders(blocks), dim=1)), None

    def forward(self, blocks: Sequence[torch.Tensor]) -> torch.Tensor:
        """Prediction ``head(z)``, shape ``(batch, target_dim)``."""
        features, _ = self.encode(blocks)
        return self.head(features)

    @classmethod
    def from_late(cls, late: LateFusionNetwork) -> "EarlyFusionNetwork":
        """The early network equal to ``late``: same weights, cross-modal blocks zero.

        Shows the nesting: late fusion is early fusion with ``W`` block-diagonal.
        """
        widths = late.encoders.widths
        hidden_dim = late.encoders.hidden_dim
        n_components = late.projections[0][0].out_features
        n_layers = sum(isinstance(m, nn.Linear) for m in late.encoders.encoders[0])
        early = cls(widths, hidden_dim, n_components, late.head.out_features, n_layers)
        early.encoders.load_state_dict(late.encoders.state_dict())
        early.head.load_state_dict(late.head.state_dict())
        weight = torch.zeros_like(early.projection[0].weight)
        bias = torch.zeros_like(early.projection[0].bias)
        for i, proj in enumerate(late.projections):
            rows = slice(i * n_components, (i + 1) * n_components)
            cols = slice(i * hidden_dim, (i + 1) * hidden_dim)
            weight[rows, cols] = proj[0].weight.detach()
            bias[rows] = proj[0].bias.detach()
        with torch.no_grad():
            early.projection[0].weight.copy_(weight)
            early.projection[0].bias.copy_(bias)
        return early
