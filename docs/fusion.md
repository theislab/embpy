# Combining embedding views

`embpy.tl.fusion` combines representations of the **same entities** from
different modalities (for example a molecule embedding, a target-protein
embedding and a text embedding of the compound). Its models take the raw
foundation-model embeddings: there is no PCA and no feature scaling unless you
ask for it.

The question the models answer is what each modality contributes to predicting
a target:

| Model | What it can learn | Held-out R² |
| --- | --- | --- |
| Unimodal, view *i* | U<sub>i</sub> + R | I<sub>i</sub> |
| Late fusion | ΣU<sub>i</sub> + R (additive across modalities) | I<sub>late</sub> |
| Early fusion | ΣU<sub>i</sub> + R + S (cross-modal interactions) | I<sub>early</sub> |

U<sub>i</sub> is information unique to modality *i*, R is information shared
(redundant) between modalities and S is synergy: information that only appears
when modalities are combined. With M modalities and one shared R these give

- R = (ΣI<sub>i</sub> − I<sub>late</sub>) / (M − 1)
- U<sub>i</sub> = I<sub>i</sub> − R
- S = I<sub>early</sub> − I<sub>late</sub>

All terms are in R² units, which add up; negative held-out R² is floored at 0
by default, because a model that predicts worse than the mean explains nothing.

## The models

Every model has one encoder per modality (`Linear → GELU` stacks, no shared
weights), so representations of different modalities do not collide.

- **`LateFusion`** projects each encoder output separately to
  `n_components` features and puts one linear head on their concatenation. The
  prediction is a sum of per-modality functions: it cannot model interactions.
  A `LateFusion` given one view is the unimodal model.
- **`EarlyFusion`** concatenates the encoder outputs and passes them through one
  dense projection, so every modality can interact with every other. It has the
  same encoders and head as `LateFusion`; the only extra parameters are the
  cross-modal blocks of the projection matrix. `EarlyFusion.from_late` builds
  the early network from a late one, and a late network is exactly an early
  one with those blocks set to zero.

Both are scikit-learn style operators. `fit(views, y)` trains on the training
entities only (AdamW, MSE, a standardised target, fixed seed) with early
stopping: 10% of the training entities (`validation_fraction`) are held out,
training stops after `patience=10` epochs without validation improvement
(at most `epochs=200`) and the best epoch is kept. The defaults are small (one
encoder layer, `hidden_dim=16`, `n_components=8`): larger networks overfit
typical cohorts of a few thousand entities, and an overfitted model
under-reports its share and distorts U, R and S.
`transform(views)` returns the learned representation as an `EmbeddingResult`;
`predict(views)` returns the network's own prediction in target units.

```python
from embpy.tl.fusion import EarlyFusion, LateFusion

late = LateFusion().fit(train_views, y_train)
early = EarlyFusion().fit(train_views, y_train)
early.predict(test_views)
```

`normalization` defaults to `"none"` (raw embeddings). `"zscore"` (per
feature, training statistics) and `"l2"` (per entity) are available, globally
or per view.

## Decomposition benchmark

`benchmark_fusion` fits every configuration on identical grouped outer folds
and scores held-out entities with a ridge readout. With no `fusions` it runs
`multimodal_configs(views)`: `uni:<view>` for each view, `late` and `early`,
all with the same settings. `decompose_benchmark` turns the result into U, R
and S per seed and fold, and their summary.

```python
from embpy.tl import benchmark_fusion
from embpy.tl.fusion.decomposition import decompose_benchmark, multimodal_configs

configs = multimodal_configs(["molecule", "protein"])
result = benchmark_fusion(views, targets, fusions=configs, groups=compound_groups, cv=5, seeds=(0, 1, 2))
per_fold, summary = decompose_benchmark(result)
```

`synthetic_pid_views` generates views with known U, R and S, to check that the
models recover them before using real data. With the defaults, 3000 entities
and 5 folds, the truth U<sub>a</sub>=0.111, U<sub>b</sub>=0.056, R=0.167,
S=0.111 is estimated as 0.108, 0.064, 0.140, 0.098; with no synergy, S is
estimated as −0.001.

Things to keep in mind:

- The decomposition is only as good as the models: early fusion must be able to
  fit the interactions, and every model needs enough data. Compare the terms
  with their spread across folds and seeds.
- Early stopping uses only training entities. Other settings can be tuned
  in inner folds (`param_grid`, `tune=True`), never on the outer test entities.
- Repeated folds and seeds are dependent; their standard deviation is
  descriptive, not a confidence interval. `result.entity_scores` keeps
  per-entity results for paired, group-aware comparisons.

## Inputs

Pass a mapping from view names to `EmbeddingResult` objects. Row IDs, entity
types and ID schemes are checked, and rows are matched by ID, not by position.
Different ID sets raise by default; `join="inner"` intersects them and reports
the dropped counts. Targets are a Series or DataFrame indexed by the same IDs.

- `views_from_anndata(adata, keys)` reads `.obsm` with unique observation IDs.
- `view_from_store(store, ids)` reads canonical IDs from a `StaticEmbeddingStore`.
- Inputs are never modified; fitted operators can be saved with `joblib`.

## Retrieval and score ensembles

`fuse_scores` and `fuse_ranks` combine per-view similarity tables (rows are
queries, columns candidates, aligned by label) into one ranking: weighted mean
score, or negative weighted mean rank with average ranks for ties. Larger output
is always better; set `higher_is_better=False` for distances.

`benchmark_fusion_retrieval` evaluates label retrieval: each held-out entity
queries the training entities. It reports `single:<view>` (cosine similarity of
the raw view), `score_mean` and `rank_mean`, with precision, recall and hit rate
at k. Queries without any relevant training candidate count as misses with
undefined recall rather than being dropped.

## Single-embedding benchmark

`benchmark_embeddings` trains standard regressors on one embedding, or on the
raw concatenation of several `obsm_keys`. A `fusion` operator, such as
`LateFusion`, can be passed and is fitted inside each training fold.

## Earlier fusion operators

embpy up to commit `4b24470` also shipped concatenation, PCA, CCA, GCCA,
Procrustes, kernel, DeepSets, gated and concat-MLP operators. They were removed
because they do not form a matched unimodal/late/early family and several of
them (CCA, GCCA, Procrustes) keep only shared directions by design, so they
cannot measure unique or synergistic information. Analyses that used them pin
that commit (see `requirements-legacy-fusion.txt` in embpy-reproducibility).
