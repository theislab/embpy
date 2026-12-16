# API Reference

This page provides automated API documentation extracted directly from the Python source code using `mkdocstrings`.

---

## Core Embedder

::: embpy.embedder.BioEmbedder

---

## Embedding Fusion

The [fusion guide](fusion.md) covers late and early fusion, the U/R/S
decomposition and paired benchmarks. Feature outputs use the standard
`EmbeddingResult` contract.

::: embpy.tl.fusion

::: embpy.tl.fusion.decomposition

::: embpy.tl.benchmark.benchmark_fusion

::: embpy.tl.benchmark.benchmark_fusion_retrieval

::: embpy.tl.benchmark.FusionBenchmarkResult

---

## Protein–Phenotype Alignment

See the [alignment guide](protein_phenotype_alignment.md) for matched inputs,
control filtering, aggregation and interpretation of the permutation test.

::: embpy.tl.protein_phenotype_alignment

::: embpy.tl.alignment_summary

::: embpy.tl.cross_modal_mantel

---

## Ordinal Alignment (TSI / QSI)

Local TSI/QSI score agreement inside each entity's k-nearest-neighbour union, from
local (small `k`) to global (`k = n - 1`, the paper's TSI/QSI). They use the authors'
code when it is installed and embpy's identical implementation otherwise.

::: embpy.tl.local_tsi

::: embpy.tl.local_qsi

::: embpy.tl.local_profile

::: embpy.tl.knn_union

::: embpy.tl.analytic_tsi_null

::: embpy.tl.permutation_null

::: embpy.tl.reference_tsi

::: embpy.tl.reference_qsi

---

## Model Wrappers

### Protein Models
::: embpy.models.protein_models

### Text & Description Models
::: embpy.models.text_models

### Molecule Models
::: embpy.models.molecule_models
