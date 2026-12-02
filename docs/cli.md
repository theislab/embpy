# Command line

`pip install embpy` adds an `embpy` command for running embeddings as pipeline steps (Nextflow, Snakemake, SLURM
jobs): one call embeds one table with one or more models and writes an `.h5ad`.

```bash
embpy embed proteins.csv --entity-type sequence --id-type sequence --id-column sequence \
    --model esm2_8M -o proteins.esm2_8M.h5ad
embpy embed drugs.csv --entity-type molecule --id-type smiles --id-column smiles \
    --model morgan_fp --model chemberta -o drugs.h5ad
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
| `--organism`, `--device`, `--pooling`, `--layer`, `--source`, `--missing` | as in `BioEmbedder.embed` |

Raw protein or DNA sequences use `--entity-type sequence --id-type sequence`; `protein` expects ids it can resolve.
Gene symbols and protein ids are resolved online, and model weights download to `HF_HOME` on first use.

## `embpy models`

Prints the model catalog as TSV with columns `model`, `family` and `extra`, the pip extra a model needs on top of
`embpy[cpu]`/`embpy[gpu]` (empty if none). Pipelines use `extra` to send each model to an environment that has it,
since some extras cannot be installed together (for example `helical` and `esm3`).

## `embpy merge`

Combines per-model outputs for the same ids, typically produced in different environments, into one `.h5ad`
(`embpy.io.merge.merge_embeddings`). Ids are outer-joined: a model that dropped an id gets a `NaN` row. The same
embedding key in two inputs is an error.
