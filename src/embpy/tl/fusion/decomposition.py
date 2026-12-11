"""Unique, redundant and synergistic information from unimodal, late and early fusion.

Scores of three model families, all trained the same way on the same folds:

* unimodal ``i`` (late fusion on one modality) captures ``U_i + R``;
* late fusion (additive across modalities) captures ``sum_i U_i + R``;
* early fusion (modalities interact) captures ``sum_i U_i + R + S``.

Scores are in R^2 units (fraction of target variance explained), which add up
for independent contributions; log-scale measures such as mutual information
do not, and give spurious terms.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from embpy.io.result import EmbeddingProvenance, EmbeddingResult

__all__ = ["synthetic_pid_views"]


def synthetic_pid_views(
    n: int,
    *,
    unique: Mapping[str, float],
    redundant: float,
    synergy: float,
    noise: float = 1.0,
    n_distractors: int = 0,
    seed: int = 0,
) -> tuple[dict[str, EmbeddingResult], pd.Series, dict]:
    """Synthetic modalities whose unique, redundant and synergistic parts are known.

    Independent standard-normal latent factors:

    * ``Z_R`` -- seen by every modality (redundant);
    * ``Z_U_i`` -- seen only by modality ``i`` (unique);
    * ``Z_S_i`` -- seen only by modality ``i``, but used by the target only through
      the product ``prod_i Z_S_i`` (synergistic).

    The target is::

        y = sqrt(redundant) Z_R + sum_i sqrt(unique_i) Z_U_i
            + sqrt(synergy) prod_i Z_S_i + sqrt(noise) eps

    Every term has mean 0 and the stated variance, and the terms are
    uncorrelated, so the variance of ``y`` is the sum of the weights. The product
    is invisible to any strict subset of modalities: its conditional mean given
    any modalities that miss one factor is 0. So a model of modality ``i`` alone
    (however nonlinear) can explain at most ``U_i + R``, an additive model at most
    ``sum U_i + R``, and only a model that combines all modalities can use ``S``.

    Modality ``i``'s features are ``[Z_R, Z_U_i, Z_S_i]`` plus ``n_distractors``
    pure-noise columns, mixed by a random orthogonal rotation, so no single
    feature is a factor.

    Parameters
    ----------
    n
        Number of entities.
    unique
        Modality name -> variance of its unique term (at least two modalities).
    redundant, synergy, noise
        Variances of the redundant, synergistic and noise terms (``noise > 0``).
    n_distractors
        Extra noise features per modality.
    seed
        Random seed.

    Returns
    -------
    views
        Modality name -> ``EmbeddingResult`` of shape ``(n, 3 + n_distractors)``.
    target
        ``pd.Series`` indexed by entity ID.
    truth
        The true decomposition as fractions of the target variance (R^2 units):
        ``{"U": {name: ...}, "R": ..., "S": ..., "noise": ...}``; they sum to 1.
    """
    names = list(unique)
    if len(names) < 2:
        raise ValueError("unique must name at least two modalities.")
    weights = [*unique.values(), redundant, synergy]
    if any(not np.isfinite(w) or w < 0 for w in weights) or not np.isfinite(noise) or noise <= 0:
        raise ValueError("Variances must be finite and nonnegative, and noise positive.")
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 2:
        raise ValueError("n must be an integer >= 2.")
    if isinstance(n_distractors, bool) or not isinstance(n_distractors, int | np.integer) or n_distractors < 0:
        raise ValueError("n_distractors must be a nonnegative integer.")

    rng = np.random.default_rng(seed)
    z_r = rng.normal(size=n)
    z_u = {name: rng.normal(size=n) for name in names}
    z_s = {name: rng.normal(size=n) for name in names}
    y = (
        np.sqrt(redundant) * z_r
        + sum(np.sqrt(unique[name]) * z_u[name] for name in names)
        + np.sqrt(synergy) * np.prod([z_s[name] for name in names], axis=0)
        + np.sqrt(noise) * rng.normal(size=n)
    )

    ids = tuple(f"entity_{i}" for i in range(n))
    views = {}
    for name in names:
        latent = np.column_stack([z_r, z_u[name], z_s[name], rng.normal(size=(n, n_distractors))])
        rotation, _ = np.linalg.qr(rng.normal(size=(latent.shape[1], latent.shape[1])))
        views[name] = EmbeddingResult(
            latent @ rotation,
            ids,
            "sample",
            "synthetic",
            EmbeddingProvenance(model=f"synthetic:{name}"),
        )

    total = sum(weights) + noise
    truth = {
        "U": {name: unique[name] / total for name in names},
        "R": redundant / total,
        "S": synergy / total,
        "noise": noise / total,
    }
    return views, pd.Series(y, index=list(ids), name="target"), truth
