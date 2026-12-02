import anndata as ad
import numpy as np
import pytest

from embpy.cli import main
from embpy.io.merge import merge_embeddings


def test_embed_then_merge_outer_joins_ids(tmp_path):
    (tmp_path / "a.csv").write_text("smiles\nCCO\nc1ccccc1\n")
    (tmp_path / "b.csv").write_text("smiles\nc1ccccc1\nCC(=O)O\n")
    for name, model in (("a", "morgan_fp"), ("b", "rdkit_fp")):
        main(["embed", str(tmp_path / f"{name}.csv"), "--entity-type", "molecule", "--id-type", "smiles",
              "--id-column", "smiles", "--model", model, "-o", str(tmp_path / f"{name}.h5ad")])  # fmt: skip
    a, b = (ad.read_h5ad(tmp_path / f"{n}.h5ad") for n in "ab")
    main(["merge", str(tmp_path / "a.h5ad"), str(tmp_path / "b.h5ad"), "-o", str(tmp_path / "m.h5ad")])
    m = ad.read_h5ad(tmp_path / "m.h5ad")

    assert m.n_obs == 3  # benzene shared, ethanol only in a, acetic acid only in b
    for src in (a, b):
        (key,) = src.obsm
        got = m.obsm[key][m.obs_names.get_indexer(src.obs_names)]
        np.testing.assert_array_equal(got, src.obsm[key])
        assert np.isnan(m.obsm[key]).all(axis=1).sum() == 1
        assert key in m.uns["embeddings"]


def test_merge_rejects_duplicate_keys(tmp_path):
    (tmp_path / "a.csv").write_text("smiles\nCCO\n")
    out = tmp_path / "a.h5ad"
    main(["embed", str(tmp_path / "a.csv"), "--entity-type", "molecule", "--id-type", "smiles",
          "--id-column", "smiles", "--model", "morgan_fp", "-o", str(out)])  # fmt: skip
    a = ad.read_h5ad(out)
    with pytest.raises(ValueError, match="more than one input"):
        merge_embeddings([a, a])
