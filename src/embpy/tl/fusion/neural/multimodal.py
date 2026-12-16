"""Unimodal, late and early fusion operators for the U / R / S benchmark.

Importing this module does not import torch; it is loaded when a model is fitted.
"""

import numpy as np
import pandas as pd

from embpy.tl.fusion._base import BaseFusion, fused_result
from embpy.tl.fusion._preprocessing import fit_preprocessing, transform_preprocessing

__all__ = ["EarlyFusion", "LateFusion"]


class _MultimodalFusion(BaseFusion):
    """Shared fit / transform / predict for the late and early fusion operators.

    Fitting, on the training entities only:

    1. align the named views by entity ID (:meth:`BaseFusion._fit_views`);
    2. optionally normalise each view (``normalization``; off by default, so
       the network sees the raw embeddings) with training-entity statistics;
    3. standardise the target to zero mean and unit variance per column;
    4. train the network with :func:`~embpy.tl.fusion.neural._multimodal.train_network`,
       with early stopping on a held-out part of the training entities.

    ``transform`` returns the network's representation (an ``EmbeddingResult``),
    which ``benchmark_fusion`` passes to its ridge readout; ``predict`` returns
    the network's own head, in the original target units.

    Parameters
    ----------
    n_components
        Representation width per modality; the output has ``M * n_components``
        features.
    hidden_dim, n_layers
        Width and depth of each modality's own encoder.
    epochs, batch_size, learning_rate, weight_decay
        Training settings, identical for every operator so that their scores are
        comparable. ``epochs`` is the maximum: training stops early (see below).
    validation_fraction, patience
        Early stopping on a seeded random ``validation_fraction`` of the
        training entities: stop after ``patience`` epochs without validation
        improvement and keep the best epoch. ``validation_fraction=0`` trains
        for exactly ``epochs`` epochs. The defaults are deliberately small
        (one layer, 16 hidden units, 8 components per modality) so that the
        models do not overfit typical benchmark cohorts.
    normalization
        ``'none'`` (default: raw embeddings), ``'zscore'`` (per feature, training
        statistics) or ``'l2'`` (per entity), for all views or as a view-name mapping.
    join
        ``'strict'`` (same entities in every view) or ``'inner'``. Array targets
        need ``'strict'``; indexed targets work with both.
    random_state
        Seed for weight initialisation and minibatch order.
    device
        Training device, ``'cpu'`` or CUDA; fitted models live on CPU.
    """

    requires_y = True
    _kind: str

    def __init__(
        self,
        n_components=8,
        hidden_dim=16,
        n_layers=1,
        epochs=200,
        batch_size=128,
        learning_rate=1e-3,
        weight_decay=1e-4,
        validation_fraction=0.1,
        patience=10,
        normalization="none",
        join="strict",
        random_state=0,
        device="cpu",
    ):
        self.n_components = n_components
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.normalization = normalization
        self.join = join
        self.random_state = random_state
        self.device = device

    def _network_class(self):
        raise NotImplementedError

    def _target(self, y, ids):
        if y is None:
            raise ValueError(f"{type(self).__name__} is supervised: fit needs regression targets y.")
        if isinstance(y, pd.Series | pd.DataFrame):
            index = y.index.astype(str)
            if not index.is_unique or not set(ids).issubset(index):
                raise ValueError("y must have unique entity IDs covering the training views.")
            values = y.set_axis(index).loc[list(ids)].to_numpy(dtype=np.float64)
        else:
            if self.join != "strict":
                raise ValueError("Array targets need join='strict'; pass an ID-indexed Series/DataFrame instead.")
            values = np.asarray(y, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[0] != len(ids) or not np.isfinite(values).all():
            raise ValueError("y must be finite and numeric, with one row per training entity.")
        return values

    def fit(self, X, y=None):
        """Train on the training entities' views and targets only."""
        from embpy.tl.fusion.neural._multimodal import train_network

        aligned = self._fit_views(X)
        for key in ("n_components", "hidden_dim", "n_layers"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
                raise ValueError(f"{key} must be a positive integer.")
        target = self._target(y, next(iter(aligned.values())).entity_ids)
        self.target_was_1d_ = np.ndim(y) == 1
        self.target_mean_ = target.mean(axis=0)
        self.target_scale_ = target.std(axis=0)
        self.target_scale_[self.target_scale_ < 1e-12] = 1.0

        blocks = fit_preprocessing(self, aligned)
        widths = [block.shape[1] for block in blocks.values()]
        network_class = self._network_class()

        def make_network():
            return network_class(widths, self.hidden_dim, self.n_components, target.shape[1], self.n_layers)

        self.network_, self.history_ = train_network(
            make_network,
            list(blocks.values()),
            (target - self.target_mean_) / self.target_scale_,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            validation_fraction=self.validation_fraction,
            patience=self.patience,
            seed=self.random_state,
            device=self.device,
        )
        self.n_epochs_ = self.history_["best_epoch"]
        self.n_features_out_ = len(widths) * self.n_components
        self.n_trainable_parameters_ = sum(p.numel() for p in self.network_.parameters())
        self.n_projection_coefficients_ = 0
        self.is_fitted_ = True
        return self

    def _infer(self, aligned, output):
        import torch

        blocks = [np.asarray(b, dtype=np.float32) for b in transform_preprocessing(self, aligned).values()]
        parts = []
        with torch.inference_mode():
            for start in range(0, blocks[0].shape[0], self.batch_size):
                batch = [torch.from_numpy(b[start : start + self.batch_size]) for b in blocks]
                features, _ = self.network_.encode(batch)
                parts.append((self.network_.head(features) if output == "prediction" else features).numpy())
        return np.concatenate(parts).astype(np.float64)

    def transform(self, X):
        """The learned representation of new entities, as an ``EmbeddingResult``."""
        aligned, coverage = self._align_transform(X)
        return fused_result(self, aligned, self._infer(aligned, "features"), coverage)

    def predict(self, X):
        """The network's own prediction, in the original target units."""
        aligned, _ = self._align_transform(X)
        prediction = self._infer(aligned, "prediction") * self.target_scale_ + self.target_mean_
        return prediction[:, 0] if self.target_was_1d_ else prediction

    def _metadata(self):
        import torch

        return {
            "supervised": True,
            "fusion": self._kind,
            "objective": "training_target_standardized_mse",
            "epochs": self.epochs,
            "best_epoch": self.n_epochs_,
            "validation_fraction": self.validation_fraction,
            "patience": self.patience,
            "trainable_parameters": self.n_trainable_parameters_,
            "torch_version": str(torch.__version__),
        }


class LateFusion(_MultimodalFusion):
    """Late fusion: separate encoder per modality, predictions added (``sum_i U_i + R``).

    Wraps :class:`~embpy.tl.fusion.neural._multimodal.LateFusionNetwork`. The
    representation ``[z_1, ..., z_M]`` has one block per modality, each computed
    from that modality alone, so any linear readout of it -- including
    ``benchmark_fusion``'s ridge -- stays additive across modalities and cannot
    use synergy. Fitted on a single view, it is the unimodal model (``U_i + R``)
    with the same encoder; pass ``FusionConfig(LateFusion(), views=[name])``.
    """

    _kind = "late"

    def _network_class(self):
        from embpy.tl.fusion.neural._multimodal import LateFusionNetwork

        return LateFusionNetwork


class EarlyFusion(_MultimodalFusion):
    """Early fusion: same encoders, modalities mixed before the nonlinearity (``sum_i U_i + R + S``).

    Wraps :class:`~embpy.tl.fusion.neural._multimodal.EarlyFusionNetwork`: the
    encoders' outputs are concatenated and pass through one dense projection,
    so the representation can contain cross-modal interaction terms. Late
    fusion is the special case with the cross-modal weights at zero; with the
    same parameters, the two differ only in those weights. Fitted on a single
    view it is identical to :class:`LateFusion` on that view (same
    architecture, same seeded initial weights).
    """

    _kind = "early"

    def _network_class(self):
        from embpy.tl.fusion.neural._multimodal import EarlyFusionNetwork

        return EarlyFusionNetwork
