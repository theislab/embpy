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

from collections.abc import Callable, Sequence

import numpy as np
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


def train_network(
    make_network: Callable[[], nn.Module],
    blocks: Sequence[np.ndarray],
    target: np.ndarray,
    *,
    epochs: int = 200,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    validation_fraction: float = 0.1,
    patience: int = 10,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[nn.Module, dict]:
    """Build and train a network with one fixed, seeded procedure.

    Unimodal, late and early models are all trained here, with the same
    optimiser (AdamW), loss (MSE), weight decay, batch size and stopping rule,
    so score differences between them reflect what each can use, not how it
    was trained.

    Early stopping: a seeded random ``validation_fraction`` of the given rows is
    held out (these are the caller's training rows; nothing else is seen).
    Training runs for at most ``epochs`` epochs and stops once the validation
    loss has not improved for ``patience`` epochs; the weights of the best
    validation epoch are returned. ``validation_fraction=0`` trains on all rows
    for exactly ``epochs`` epochs.

    Parameters
    ----------
    make_network
        Called with no arguments to create the untrained network. It runs under
        the seed, so the initial weights are reproducible too.
    blocks
        One ``(n, width_i)`` array per modality, rows aligned.
    target
        ``(n, target_dim)`` (or ``(n,)``) finite regression targets, already
        scaled as the caller wants them.
    epochs, batch_size, learning_rate, weight_decay
        AdamW training settings; minibatches are reshuffled every epoch.
        ``epochs`` is the maximum when early stopping is on.
    validation_fraction, patience
        Early-stopping split (``0 <= validation_fraction < 1``) and the number
        of epochs without validation improvement before stopping.
    seed
        Seeds weight initialisation, the validation split and minibatch order.
        The caller's global torch random state is restored afterwards.
    device
        ``"cpu"`` or a CUDA device for training; the returned network is on CPU.

    Returns
    -------
    network
        The trained network (best validation epoch), on CPU and in eval mode.
    history
        ``{"train": [...], "validation": [...], "best_epoch": int}``: mean
        training and validation loss per epoch (validation empty without a
        split) and the 1-based epoch whose weights were kept.
    """
    for name, value in (("epochs", epochs), ("batch_size", batch_size), ("patience", patience)):
        if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite.")
    if not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite.")
    if not np.isfinite(validation_fraction) or not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1).")

    arrays = [np.asarray(b, dtype=np.float32) for b in blocks]
    y = np.asarray(target, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    n = y.shape[0]
    if y.ndim != 2 or not np.isfinite(y).all():
        raise ValueError("target must be a finite (n,) or (n, target_dim) array.")
    if not arrays or any(a.ndim != 2 or a.shape[0] != n for a in arrays):
        raise ValueError("blocks must be 2-D arrays with one row per target row.")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("blocks must be finite.")

    rng = np.random.default_rng(seed)
    n_validation = int(round(validation_fraction * n))
    if validation_fraction > 0 and not 1 <= n_validation < n:
        raise ValueError("validation_fraction leaves no validation or no training rows.")
    shuffled = rng.permutation(n)
    validation, fit_rows = np.sort(shuffled[:n_validation]), np.sort(shuffled[n_validation:])

    torch_device = torch.device(device)
    cuda = [torch_device.index or 0] if torch_device.type == "cuda" else []
    # fork_rng restores the caller's random state, also when training raises.
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(int(seed))
        network = make_network().to(torch_device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        inputs = [torch.from_numpy(a).to(torch_device) for a in arrays]
        truth = torch.from_numpy(y).to(torch_device)
        held_out = torch.as_tensor(validation, device=torch_device)
        history: dict = {"train": [], "validation": [], "best_epoch": epochs}
        best_loss, best_state, stale = np.inf, None, 0
        for epoch in range(1, epochs + 1):
            network.train()
            order, total = fit_rows[rng.permutation(len(fit_rows))], 0.0
            for start in range(0, len(order), batch_size):
                rows = torch.as_tensor(order[start : start + batch_size], device=torch_device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(network([x[rows] for x in inputs]), truth[rows])
                if not torch.isfinite(loss):
                    raise ValueError("Training produced a nonfinite loss; lower learning_rate or rescale inputs.")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(rows)
            history["train"].append(total / len(order))
            if not n_validation:
                continue
            network.eval()
            with torch.no_grad():
                loss = float(torch.nn.functional.mse_loss(network([x[held_out] for x in inputs]), truth[held_out]))
            history["validation"].append(loss)
            if loss < best_loss:
                best_loss, stale, history["best_epoch"] = loss, 0, epoch
                best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)
    return network.eval().cpu(), history
