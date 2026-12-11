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
