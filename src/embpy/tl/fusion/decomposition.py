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

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from embpy.io.result import EmbeddingProvenance, EmbeddingResult

__all__ = ["decompose_benchmark", "decompose_terms", "multimodal_configs", "synthetic_pid_views"]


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


def decompose_terms(
    scores: Mapping[str, float],
    *,
    unimodal: Mapping[str, str],
    late: str,
    early: str,
    floor: bool = True,
) -> dict:
    """Unique, redundant and synergistic terms from unimodal, late and early scores.

    With ``M`` modalities, scores ``I_i`` (unimodal ``i``), ``I_late`` and
    ``I_early`` satisfy ``I_i = U_i + R``, ``I_late = sum_i U_i + R`` and
    ``I_early = sum_i U_i + R + S``: ``M + 2`` equations in ``M + 2`` unknowns, so

    * ``R = (sum_i I_i - I_late) / (M - 1)``
    * ``U_i = I_i - R``
    * ``S = I_early - I_late``

    For two modalities: ``R = I_1 + I_2 - I_late``, ``U_1 = I_late - I_2``,
    ``U_2 = I_late - I_1``. With more than two, this assumes one redundancy
    shared by all modalities. The terms always add up to ``I_early``.

    Parameters
    ----------
    scores
        Configuration name -> score in R^2 units (fraction of target variance
        explained on held-out data).
    unimodal
        Modality name -> name of its unimodal configuration in ``scores``
        (at least two modalities).
    late, early
        Names of the late and early fusion configurations in ``scores``.
    floor
        Clip scores below 0 to 0 first (default). A held-out R^2 below 0 means
        the model did worse than predicting the training mean -- it extracted no
        usable information, not "negative" information -- and left unclipped it
        distorts every term (e.g. an overfitted late model inflates ``S``). The
        terms themselves are not clipped: a negative term is estimation error
        or a model that falls short, and is reported as such.

    Returns
    -------
    dict
        ``{"U": {modality: ...}, "R": ..., "S": ..., "total": I_early,
        "scores": {name: score used}, "raw_scores": {name: score given}}``.
    """
    if len(unimodal) < 2:
        raise ValueError("unimodal must map at least two modalities to their configurations.")
    needed = [*unimodal.values(), late, early]
    missing = [name for name in needed if name not in scores]
    if missing:
        raise KeyError(f"scores has no entry for configurations {missing}.")
    raw = {name: float(scores[name]) for name in needed}
    if not all(np.isfinite(value) for value in raw.values()):
        raise ValueError("scores must be finite.")
    used = {name: max(value, 0.0) for name, value in raw.items()} if floor else dict(raw)

    m = len(unimodal)
    single = {modality: used[config] for modality, config in unimodal.items()}
    redundant = (sum(single.values()) - used[late]) / (m - 1)
    return {
        "U": {modality: value - redundant for modality, value in single.items()},
        "R": redundant,
        "S": used[early] - used[late],
        "total": used[early],
        "scores": used,
        "raw_scores": raw,
    }


def multimodal_configs(
    view_names: Sequence[str],
    *,
    param_grid: Mapping[str, Sequence] | None = None,
    **settings: Any,
) -> dict:
    """Unimodal, late and early configurations with identical settings, for ``benchmark_fusion``.

    Returns ``{"uni:<view>": ..., "late": ..., "early": ...}``: one
    :class:`~embpy.tl.fusion.FusionConfig` per unimodal model (a
    :class:`~embpy.tl.fusion.LateFusion` restricted to that view), one late and
    one early fusion over all views. Every operator gets the same ``settings``
    and the same ``param_grid``, so the three model families differ only in how
    modalities are combined. Pass the result as ``benchmark_fusion(views,
    targets, fusions=..., include_single=False)``; the names are the ones
    :func:`decompose_benchmark` expects.

    Parameters
    ----------
    view_names
        The modalities, at least two, as named in the views given to the benchmark.
    param_grid
        Optional operator settings to tune in inner folds (``tune=True``), applied
        identically to every configuration.
    **settings
        Constructor settings for ``LateFusion`` / ``EarlyFusion`` (``epochs``,
        ``hidden_dim``, ``n_components``, ...).
    """
    from embpy.tl.fusion import EarlyFusion, FusionConfig, LateFusion

    names = list(view_names)
    if len(names) < 2 or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("view_names must be at least two distinct, nonempty names.")
    allowed = set(LateFusion().get_params())
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"Unknown settings {sorted(unknown)}; allowed: {sorted(allowed)}.")
    grid = None if param_grid is None else dict(param_grid)
    if grid is not None and not set(grid) <= allowed:
        raise ValueError(f"param_grid has unknown settings {sorted(set(grid) - allowed)}.")

    configs = {f"uni:{name}": FusionConfig(LateFusion(**settings), views=[name], param_grid=grid) for name in names}
    configs["late"] = FusionConfig(LateFusion(**settings), views=names, param_grid=grid)
    configs["early"] = FusionConfig(EarlyFusion(**settings), views=names, param_grid=grid)
    return configs


def decompose_benchmark(
    result: Any,
    *,
    metric: str = "r2",
    floor: bool = True,
    unimodal: Mapping[str, str] | None = None,
    late: str = "late",
    early: str = "early",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """U, R, S for every seed and fold of a ``benchmark_fusion`` result, and their summary.

    All configurations of a benchmark are scored on the same held-out folds, so
    each seed/fold gives one paired set of scores and one decomposition
    (:func:`decompose_terms`). The summary is the mean and standard deviation
    over those folds; fold standard deviations describe variability, they are
    not confidence intervals.

    Parameters
    ----------
    result
        A ``FusionBenchmarkResult`` from ``benchmark_fusion``, run with the
        configurations of :func:`multimodal_configs`.
    metric
        Score column in R^2 units; ``"r2"`` (default).
    floor
        Clip scores below 0 before decomposing, as in :func:`decompose_terms`.
    unimodal
        Modality -> unimodal configuration name. Default: every configuration
        named ``"uni:<modality>"``.
    late, early
        Names of the late and early configurations.

    Returns
    -------
    per_fold
        One row per seed/fold: ``seed``, ``fold``, ``U:<modality>``, ``R``, ``S``,
        ``total`` and the scores used, ``score:<configuration>``.
    summary
        One row per term (``U:<modality>``, ``R``, ``S``, ``total``) with
        ``mean``, ``sd`` and ``n_folds``.
    """
    scores = result.scores
    if metric not in scores.columns:
        raise KeyError(f"Benchmark scores have no column {metric!r}.")
    if unimodal is None:
        unimodal = {
            name.removeprefix("uni:"): name for name in scores["configuration"].unique() if name.startswith("uni:")
        }

    rows = []
    for (seed, fold), group in scores.groupby(["seed", "fold"], sort=True):
        fold_scores = dict(zip(group["configuration"], group[metric], strict=True))
        terms = decompose_terms(fold_scores, unimodal=unimodal, late=late, early=early, floor=floor)
        rows.append(
            {
                "seed": seed,
                "fold": fold,
                **{f"U:{modality}": value for modality, value in terms["U"].items()},
                "R": terms["R"],
                "S": terms["S"],
                "total": terms["total"],
                **{f"score:{name}": value for name, value in terms["scores"].items()},
            }
        )
    per_fold = pd.DataFrame(rows)
    term_columns = [f"U:{modality}" for modality in unimodal] + ["R", "S", "total"]
    summary = pd.DataFrame(
        {
            "mean": per_fold[term_columns].mean(),
            "sd": per_fold[term_columns].std(ddof=1),
            "n_folds": per_fold[term_columns].count(),
        }
    )
    return per_fold, summary
