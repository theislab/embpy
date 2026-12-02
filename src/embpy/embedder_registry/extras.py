"""Which pip extra installs the optional backend behind each wrapper.

An optional dependency belongs to a *wrapper class*, not to an individual
registry key -- ``boltz2``, ``boltz2_pairwise`` and ``boltz2_both`` all share
``Boltz2Wrapper`` and all need the same ``boltz`` extra. So this maps wrapper
class **name** to extra name.

Names are plain strings on purpose: importing this module must never import a
backend, since its whole job is to explain what happens when a backend is
missing.

Only wrappers whose backend lives behind an extra appear here. Wrappers covered
by ``embpy[cpu]`` / ``embpy[gpu]`` are absent. Single-cell wrappers are keyed by
``SCModelCard.wrapper_class_name`` (they live in ``_SC_MODEL_REGISTRY``, not
``MODEL_REGISTRY``). A wrapper missing from this table is not an error: the
caller falls back to naming the module from the import traceback.

Used by :func:`embpy.embedder._get_model` to turn a failed optional import into
advice a user can act on, and by ``embpy models`` (via :func:`extra_for`) to tell
pipelines which environment a model needs.
"""

from __future__ import annotations

WRAPPER_EXTRAS: dict[str, str] = {
    "AlphaGenomeWrapper": "alphagenome",
    "Boltz2Wrapper": "boltz",
    "BorzoiWrapper": "seqmodels",
    # CaduceusWrapper was missing, so a machine without mamba-ssm got a bare
    # ModelLoadError with no install advice -- the failure that made the gene
    # notebook look as though Caduceus were simply unavailable.
    "CaduceusWrapper": "caduceus",
    "ESM3Wrapper": "esm3",
    "ESMCWrapper": "esm3",
    "EnformerWrapper": "seqmodels",
    "Evo2Wrapper": "evo2",
    "EvoWrapper": "evo",
    "MiniMolWrapper": "minimol",
    "NucleotideTransformerV3Wrapper": "ntv3",
    "ScoobyWrapper": "scooby",
    # single-cell (helical backends)
    "Cell2SentenceWrapper": "helical",
    "GeneformerWrapper": "helical",
    "ScGPTWrapper": "helical",
    "TahoeWrapper": "helical",
    "TranscriptFormerWrapper": "helical",
    "UCEWrapper": "helical",
    "StackWrapper": "stack",
    "StateEmbeddingWrapper": "state",
}

# Extras that depend on the checkpoint, not the wrapper: the `flashzoi_*` keys are Borzoi checkpoints with
# `flashed = true`, which import flash_attn (the other `borzoi_*` keys do not).
KEY_PREFIX_EXTRAS: dict[str, str] = {"flashzoi": "flashzoi"}

# Backends no embpy extra installs (git-only, or simply not declared): install line per wrapper.
MANUAL_BACKENDS: dict[str, str] = {
    "MHGGNNWrapper": "git+https://github.com/GT4SD/mhg-gnn.git",
    "MolEWrapper": "git+https://github.com/recursionpharma/mole_public.git",
    "ScVIToolsWrapper": "scvi-tools",
}


# Wrappers that never use a GPU: fingerprints, hosted APIs, PCA. Static lookup tables (family "static") neither.
CPU_ONLY_WRAPPERS = {"RDKitWrapper", "APIEmbeddingWrapper", "AlphaGenomeWrapper", "PCAEmbedding"}


def uses_gpu(family: str, wrapper_name: str) -> bool:
    """Whether a model's backend runs on a GPU when one is available (pipelines only request GPUs for these)."""
    return family != "static" and wrapper_name not in CPU_ONLY_WRAPPERS


def extra_for(key: str, wrapper_name: str) -> str:
    """Extra a model needs beyond ``embpy[cpu]``/``[gpu]``: "" if none, "manual" if no extra provides it."""
    for prefix, extra in KEY_PREFIX_EXTRAS.items():
        if key.startswith(prefix):
            return extra
    if wrapper_name in MANUAL_BACKENDS:
        return "manual"
    return WRAPPER_EXTRAS.get(wrapper_name, "")


__all__ = ["CPU_ONLY_WRAPPERS", "KEY_PREFIX_EXTRAS", "MANUAL_BACKENDS", "WRAPPER_EXTRAS", "extra_for", "uses_gpu"]
