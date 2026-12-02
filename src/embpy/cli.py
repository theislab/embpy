"""``embpy`` command line: one embedding step per call, for pipelines (Nextflow, Snakemake, SLURM).

    embpy embed ids.csv --entity-type protein --model esm2_8M --id-column id -o out.h5ad
    embpy models [--category protein]
    embpy merge a.h5ad b.h5ad -o merged.h5ad
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _embed(a: argparse.Namespace) -> None:
    from embpy import BioEmbedder

    data: object = str(a.input)
    kw: dict = {}
    if a.input.suffix == ".h5ad":
        import anndata as ad

        data = ad.read_h5ad(a.input)
        kw["anndata_axis"] = a.axis
        if a.id_column:
            kw[f"{a.axis or 'obs'}_column"] = a.id_column
    elif a.id_column:
        kw["id_column"] = a.id_column
    if a.layer is not None:
        kw["layer"] = a.layer
    adata = BioEmbedder(device=a.device, organism=a.organism).embed(
        data,
        entity_type=a.entity_type,
        model=a.model,
        id_type=a.id_type,
        pooling_strategy=a.pooling,
        embedding_source=a.source,
        missing=a.missing,
        output="anndata",
        **kw,
    )
    adata.write_h5ad(a.output)


def model_extra(embedder: object, key: str) -> str:
    """The pip extra a model key needs beyond ``embpy[cpu]``/``[gpu]`` ("" if none): picks a pipeline's env."""
    from embpy.embedder_registry.extras import WRAPPER_EXTRAS
    from embpy.models.singlecell_models import _SC_MODEL_REGISTRY

    if key.startswith("flashzoi"):  # Borzoi checkpoints with `flashed = true` (see the flashzoi extra)
        return "flashzoi"
    seq = getattr(embedder, "_available_models", {})
    cls = seq[key][0].__name__ if key in seq else getattr(_SC_MODEL_REGISTRY.get(key), "wrapper_class_name", "")
    return WRAPPER_EXTRAS.get(cls, "")


def _models(a: argparse.Namespace) -> None:
    from embpy import BioEmbedder

    e = BioEmbedder(device="cpu")
    cat = e.model_catalog(a.category)
    cat["extra"] = [model_extra(e, k) for k in cat["model"]]
    cat.to_csv(sys.stdout, sep="\t", index=False)


def _merge(a: argparse.Namespace) -> None:
    import anndata as ad

    from embpy.io.merge import merge_embeddings

    merge_embeddings([ad.read_h5ad(p) for p in a.inputs]).write_h5ad(a.output)


def main(argv: list[str] | None = None) -> None:
    from embpy import __version__

    p = argparse.ArgumentParser(prog="embpy", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=f"embpy {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed", help="embed ids from a CSV/TSV/Parquet table or .h5ad; write .h5ad")
    e.add_argument("input", type=Path)
    e.add_argument("-o", "--output", type=Path, required=True)
    e.add_argument("--entity-type", required=True, help="gene, protein, molecule, text, cell, ...")
    e.add_argument("--model", required=True, action="append", help="repeat for several models in one env")
    e.add_argument("--id-type", help="e.g. symbol, ensembl_id, uniprot_id, sequence, smiles")
    e.add_argument("--id-column", help="table column (or .obs/.var column for .h5ad) holding the ids")
    e.add_argument("--axis", choices=["obs", "var"], help=".h5ad axis the ids live on")
    e.add_argument("--organism", default="human")
    e.add_argument("--device", default="auto")
    e.add_argument("--pooling", default="mean")
    e.add_argument("--layer", type=int)
    e.add_argument("--source", default="auto", help="auto, model, static")
    e.add_argument("--missing", choices=["error", "nan"], default="error")
    e.set_defaults(func=_embed)

    m = sub.add_parser("models", help="list model keys as TSV (model, family)")
    m.add_argument("--category", default="all")
    m.set_defaults(func=_models)

    g = sub.add_parser("merge", help="combine per-model .h5ad outputs of the same ids into one .h5ad")
    g.add_argument("inputs", type=Path, nargs="+")
    g.add_argument("-o", "--output", type=Path, required=True)
    g.set_defaults(func=_merge)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
