"""``embpy`` command line: one embedding step per call, for pipelines (Nextflow, Snakemake, SLURM).

::

    embpy embed ids.csv --entity-type protein --model esm2_8M --id-column id -o out.h5ad
    embpy models [--category protein]
    embpy merge a.h5ad b.h5ad -o merged.h5ad
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embpy import BioEmbedder


# embed() keywords the CLI already sets; --set may not override them
_OWN_FLAGS = {"entity_type", "model", "id_type", "pooling_strategy", "embedding_source", "missing", "output", "layer",
              "id_column", "anndata_axis", "obs_column", "var_column", "identifiers", "input_path", "organism"}  # fmt: skip


def _embed(a: argparse.Namespace) -> None:
    from embpy import BioEmbedder

    data, kw = str(a.input), {}
    if a.input.suffix.lower() == ".h5ad":
        import anndata as ad

        data = ad.read_h5ad(a.input)
        axis = a.axis
        if a.id_column and axis is None:  # the axis that has the column; embpy's own default otherwise
            axis = "var" if a.id_column in data.var and a.id_column not in data.obs else "obs"
        kw["anndata_axis"] = axis
        if a.id_column:
            kw[f"{axis}_column"] = a.id_column
    elif a.id_column:
        kw["id_column"] = a.id_column
    if a.layer is not None:
        kw["layer"] = a.layer
    for item in a.set:  # KEY=VALUE, VALUE parsed as JSON when it is JSON (1, true, null, [..]), else a string
        k, eq, v = item.partition("=")
        if not eq or k in _OWN_FLAGS:
            sys.exit(f"embpy embed: --set needs KEY=VALUE with a KEY that has no flag of its own, got {item!r}")
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    before = set(getattr(data, "uns", {}).get("embeddings", {}))  # an .h5ad input may carry earlier runs' keys
    embedder = BioEmbedder(device=a.device, organism=a.organism)
    adata = embedder.embed(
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
    seq = getattr(embedder, "_available_models", {})
    fingerprints = {m for m in a.model if m in seq and seq[m][0].__name__ == "RDKitWrapper"}
    _check_not_degenerate(adata, set(adata.uns.get("embeddings", {})) - before, fingerprints)
    adata.write_h5ad(a.output)


def _check_not_degenerate(adata: object, keys: set[str], exempt: set[str]) -> None:
    """Refuse an all-zero embedding from a learned model: the backend did not run (e.g. Boltz-2 before its fix).

    Only ``keys`` (written by this call) are checked, and not models in ``exempt``: RDKit fingerprints of tiny
    molecules are legitimately all zero (no torsions in ethanol). Keeps the native dtype (no float64 copy).
    """
    import numpy as np

    blocks = adata.uns.get("embeddings", {})  # type: ignore[attr-defined]
    for store in (adata.obsm, adata.varm):  # type: ignore[attr-defined]
        for k in keys & set(store):
            model = blocks.get(k, {}).get("provenance", {}).get("model", k)  # the key itself can be custom (--set key=)
            m = np.asarray(store[k])
            if not m.size:
                continue
            finite = np.isfinite(m)
            if not finite.any():
                sys.exit(f"embpy embed: {k} has no embedded id (every row is NaN); refusing to write it")
            if model not in exempt and not np.any(m[finite]):
                sys.exit(f"embpy embed: {k} is all zeros, so the {model} backend did not run; refusing to write it")


def _wrapper_name(embedder: BioEmbedder, key: str) -> str:
    from embpy.models.singlecell_models import _SC_MODEL_REGISTRY

    seq = embedder._available_models
    return seq[key][0].__name__ if key in seq else getattr(_SC_MODEL_REGISTRY.get(key), "wrapper_class_name", "")


def _models(a: argparse.Namespace) -> None:
    from embpy import BioEmbedder

    e = BioEmbedder(device="cpu")
    cat = e.model_catalog(a.category)
    if cat.empty:
        sys.exit(f"embpy models: no models in category {a.category!r}")
    from embpy.embedder_registry.extras import extra_for, uses_gpu

    wrappers = [_wrapper_name(e, k) for k in cat["model"]]
    cat["extra"] = [extra_for(k, w) for k, w in zip(cat["model"], wrappers, strict=True)]
    cat["gpu"] = [str(uses_gpu(f, w)).lower() for f, w in zip(cat["family"], wrappers, strict=True)]
    cat.to_csv(sys.stdout, sep="\t", index=False)


def _merge(a: argparse.Namespace) -> None:
    import anndata as ad

    from embpy.io.merge import merge_embeddings

    merge_embeddings([ad.read_h5ad(p) for p in a.inputs]).write_h5ad(a.output)


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``embpy`` console script."""
    from embpy import __version__

    p = argparse.ArgumentParser(prog="embpy", description="embpy command line: one embedding step per call.")
    p.add_argument("--version", action="version", version=f"embpy {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed", help="embed ids from a CSV/TSV/Parquet table or .h5ad; write .h5ad")
    e.add_argument("input", type=Path)
    e.add_argument("-o", "--output", type=Path, required=True)
    e.add_argument("--entity-type", required=True, help="gene, protein, molecule, text, cell, ...")
    e.add_argument("--model", required=True, action="append", help="repeat for several models in one env")
    e.add_argument("--id-type", help="e.g. symbol, ensembl_id, uniprot_id, sequence, smiles")
    e.add_argument("--id-column", help="table column (or .obs/.var column for .h5ad) holding the ids")
    e.add_argument(
        "--axis", choices=["obs", "var"], help=".h5ad only: axis the ids live on (default: the one with --id-column)"
    )
    e.add_argument("--organism", default="human")
    e.add_argument("--device", default="auto")
    e.add_argument("--pooling", default="mean")
    e.add_argument("--layer", type=int)
    e.add_argument("--source", default="auto", help="auto, model, static")
    e.add_argument("--missing", choices=["error", "nan"], default="error")
    e.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="any other BioEmbedder.embed keyword"
    )
    e.set_defaults(func=_embed)

    m = sub.add_parser("models", help="list model keys as TSV (model, family, extra, gpu)")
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
