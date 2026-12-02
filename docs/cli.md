# Command line

`pip install embpy` adds an `embpy` command for running embeddings as pipeline steps (Nextflow, Snakemake, SLURM
jobs): one call embeds one table with one or more models and writes an `.h5ad`.

```bash
embpy embed proteins.csv --entity-type sequence --id-type sequence --id-column sequence \
    --model esm2_8M -o proteins.esm2_8M.h5ad
embpy embed drugs.csv --entity-type molecule --id-type smiles --id-column smiles \
    --model morgan_fp --model chemberta2MTR -o drugs.h5ad
embpy merge proteins.esm2_8M.h5ad proteins.esm2_650M.h5ad -o proteins.h5ad
embpy models --category protein
```

## `embpy embed`

Wraps `BioEmbedder(device, organism).embed(..., output="anndata")` and writes the result with `write_h5ad`.
Input is a `.csv`/`.tsv`/`.parquet` table or an `.h5ad` (ids from `--id-column` on `--axis`, or the axis names).

| Option | Meaning |
| --- | --- |
| `--entity-type` | `gene`, `protein`, `molecule`, `sequence`, `text`, `cell`, `perturbation` |
| `--model` | model key; repeat for several models in one environment |
| `--id-type` | e.g. `symbol`, `ensembl_id`, `uniprot_id`, `smiles`, `sequence` |
| `--id-column` | table column (or `.obs`/`.var` column) with the ids |
| `--axis` | `.h5ad` only: `obs` or `var`; defaults to the axis that has `--id-column` |
| `--organism`, `--device` | as in `BioEmbedder(...)` |
| `--pooling`, `--layer`, `--source`, `--missing` | as in `BioEmbedder.embed` |
| `--set KEY=VALUE` | any other `BioEmbedder.embed` keyword, e.g. `--set preprocessing=none --set batch_size=4`; `VALUE` is parsed as JSON when it is JSON. Unknown keywords are ignored by `embed`, so check spelling. |

Raw protein or DNA sequences use `--entity-type sequence --id-type sequence`; `protein` expects ids it can resolve.
Gene symbols and protein ids are resolved online, and model weights download to `HF_HOME` on first use.

## `embpy models`

Prints the model catalog as TSV with columns `model`, `family`, `extra` and `gpu`, the pip extra a model needs on top of
`embpy[cpu]`/`embpy[gpu]`: empty if none, `manual` if no extra installs it (scvi-tools, the git-only MHG-GNN and
MolE). `gpu` is `false` for models that never use one (RDKit fingerprints, hosted APIs, static lookup tables, PCA),
so pipelines can keep those off GPU queues. Pipelines use `extra` to send each model to an environment that has it,
since some extras cannot be installed together (for example `helical` and `esm3`).

## `embpy merge`

Combines per-model outputs for the same ids, typically produced in different environments, into one `.h5ad`
(`embpy.io.merge.merge_embeddings`). Only embpy's embedding keys (those in `.uns["embeddings"]`) are combined.

- Outputs of table input (embpy-built AnnData) are outer-joined on their ids: a model that dropped an id gets a
  `NaN` row.
- Outputs of `.h5ad` input must share `obs_names`/`var_names`; the first is kept whole (`.X`, layers, other keys)
  and the others add their embeddings. Keys every input has (from an earlier embpy run on the input) are kept once.

A key new in two inputs is an error, and so is mixing the two kinds.
