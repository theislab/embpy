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
    (tmp_path / "b.csv").write_text("smiles\nCCO\n")
    main(["embed", str(tmp_path / "b.csv"), "--entity-type", "molecule", "--id-type", "smiles",
          "--id-column", "smiles", "--model", "rdkit_fp", "-o", str(tmp_path / "b.h5ad")])  # fmt: skip
    b = ad.read_h5ad(tmp_path / "b.h5ad")
    with pytest.raises(ValueError, match="more than one input"):  # morgan_fp twice, but not in every input
        merge_embeddings([a, a, b])


def _embed(src, out, model, *extra):
    main(
        [
            "embed",
            str(src),
            "--entity-type",
            "molecule",
            "--id-type",
            "smiles",
            "--model",
            model,
            "-o",
            str(out),
            *extra,
        ]
    )


def test_merge_h5ad_inputs_keeps_the_input_object(tmp_path):
    smiles = ["CCO", "c1ccccc1", "CC(=O)O"]
    src = ad.AnnData(np.eye(3, 2, dtype=np.float32), obs={"smiles": smiles}, var={"g": ["a", "b"]})
    src.obs_names, src.var_names = ["c0", "c1", "c2"], ["a", "b"]
    src.layers["counts"] = src.X.copy()
    src.obsm["X_pca"] = np.ones((3, 2))
    src.uns["note"] = "keep"
    src.write_h5ad(tmp_path / "in.h5ad")
    for model in ("morgan_fp", "rdkit_fp"):
        _embed(tmp_path / "in.h5ad", tmp_path / f"{model}.h5ad", model, "--id-column", "smiles")
    main(["merge", str(tmp_path / "morgan_fp.h5ad"), str(tmp_path / "rdkit_fp.h5ad"), "-o", str(tmp_path / "m.h5ad")])
    m = ad.read_h5ad(tmp_path / "m.h5ad")

    np.testing.assert_array_equal(m.X, src.X)
    np.testing.assert_array_equal(m.layers["counts"], src.X)
    assert m.uns["note"] == "keep"
    np.testing.assert_array_equal(m.obsm["X_pca"], src.obsm["X_pca"])  # non-embpy keys pass through untouched
    for model in ("morgan_fp", "rdkit_fp"):
        key = f"X_emb__molecule__{model}__pool_mean"
        np.testing.assert_array_equal(m.obsm[key], ad.read_h5ad(tmp_path / f"{model}.h5ad").obsm[key])


def test_h5ad_id_column_found_on_var(tmp_path):
    src = ad.AnnData(np.zeros((1, 2), dtype=np.float32), var={"smiles": ["CCO", "c1ccccc1"]})
    src.write_h5ad(tmp_path / "in.h5ad")
    _embed(tmp_path / "in.h5ad", tmp_path / "out.h5ad", "morgan_fp", "--id-column", "smiles")
    out = ad.read_h5ad(tmp_path / "out.h5ad")
    assert "X_emb__molecule__morgan_fp__pool_mean" in out.varm


def test_models_reports_the_extra_each_model_needs(capsys):
    main(["models"])
    extra = {r[0]: r[2] for r in (line.split("\t") for line in capsys.readouterr().out.splitlines()[1:])}
    assert extra["morgan_fp"] == "" and extra["esm2_8M"] == ""
    assert extra["scgpt"] == "helical" and extra["boltz2"] == "boltz" and extra["flashzoi_v0"] == "flashzoi"


def test_models_reports_which_models_use_a_gpu(capsys):
    main(["models"])
    rows = [line.split("\t") for line in capsys.readouterr().out.splitlines()]
    gpu = {r[0]: r[3] for r in rows[1:]}
    assert rows[0] == ["model", "family", "extra", "gpu"]
    assert gpu["esm2_8M"] == "true" and gpu["scgpt"] == "true"
    assert gpu["morgan_fp"] == gpu["openai_small"] == gpu["genept"] == gpu["pca"] == "false"


def test_set_passes_embed_keywords(tmp_path, monkeypatch):
    import embpy

    seen = {}

    def fake_embed(self, data, **kw):
        seen.update(kw)
        return ad.AnnData(np.zeros((1, 1)))

    monkeypatch.setattr(embpy.BioEmbedder, "embed", fake_embed)
    (tmp_path / "a.csv").write_text("smiles\nCCO\n")
    _embed(tmp_path / "a.csv", tmp_path / "a.h5ad", "morgan_fp", "--set", "batch_size=4", "--set", "preprocessing=none")
    assert seen["batch_size"] == 4 and seen["preprocessing"] == "none"


def test_merge_h5ad_inputs_that_already_carry_an_embedding(tmp_path):
    src = ad.AnnData(np.zeros((2, 1), dtype=np.float32), obs={"smiles": ["CCO", "c1ccccc1"]})
    src.write_h5ad(tmp_path / "in.h5ad")
    _embed(tmp_path / "in.h5ad", tmp_path / "s1.h5ad", "morgan_fp", "--id-column", "smiles")
    for model in ("rdkit_fp", "maccs_fp"):
        _embed(tmp_path / "s1.h5ad", tmp_path / f"{model}.h5ad", model, "--id-column", "smiles")
    m = merge_embeddings([ad.read_h5ad(tmp_path / f"{n}.h5ad") for n in ("rdkit_fp", "maccs_fp")])
    assert {k.split("__")[2] for k in m.obsm} == {"morgan_fp", "rdkit_fp", "maccs_fp"}
    with pytest.raises(ValueError, match="more than one input"):  # a key new in two inputs is still a clash
        merge_embeddings([ad.read_h5ad(tmp_path / "rdkit_fp.h5ad")] * 2 + [ad.read_h5ad(tmp_path / "s1.h5ad")])


def test_set_rejects_own_flags_and_missing_value(tmp_path):
    (tmp_path / "a.csv").write_text("smiles\nCCO\n")
    for bad in ("output=table", "organism=mouse", "batch_size"):
        with pytest.raises(SystemExit, match="--set needs KEY=VALUE"):
            _embed(tmp_path / "a.csv", tmp_path / "a.h5ad", "morgan_fp", "--id-column", "smiles", "--set", bad)


def test_models_marks_manual_backends(capsys):
    main(["models", "--category", "single_cell"])
    extra = {r[0]: r[2] for r in (line.split("\t") for line in capsys.readouterr().out.splitlines()[1:])}
    assert extra["scvi"] == "manual"


def test_embed_refuses_all_zero_embeddings(tmp_path, monkeypatch):
    import embpy

    def zero_embed(self, data, **kw):
        a = ad.AnnData(np.zeros((2, 1), dtype=np.float32))
        a.obsm["X_emb__x__m__pool_mean"] = np.zeros((2, 4))
        a.uns["embeddings"] = {"X_emb__x__m__pool_mean": {}}
        return a

    monkeypatch.setattr(embpy.BioEmbedder, "embed", zero_embed)
    (tmp_path / "a.csv").write_text("smiles\nCCO\nCC\n")
    with pytest.raises(SystemExit, match="all zeros"):
        _embed(tmp_path / "a.csv", tmp_path / "a.h5ad", "morgan_fp")
    assert not (tmp_path / "a.h5ad").exists()


def test_all_zero_fingerprints_of_tiny_molecules_are_kept(tmp_path):
    (tmp_path / "a.csv").write_text("smiles\nCCO\nCC\n")  # no torsions: a legitimately all-zero torsion_fp
    _embed(tmp_path / "a.csv", tmp_path / "a.h5ad", "torsion_fp", "--id-column", "smiles")
    assert not ad.read_h5ad(tmp_path / "a.h5ad").obsm["X_emb__molecule__torsion_fp__pool_mean"].any()


def test_merge_chained_table_outputs_keeps_the_shared_key_once(tmp_path):
    (tmp_path / "a.csv").write_text("smiles\nCCO\nc1ccccc1\n")
    _embed(tmp_path / "a.csv", tmp_path / "s1.h5ad", "morgan_fp", "--id-column", "smiles")  # a standalone output
    for model in ("rdkit_fp", "maccs_fp"):
        _embed(tmp_path / "s1.h5ad", tmp_path / f"{model}.h5ad", model)  # ids: s1's obs_names (canonical SMILES)
    m = merge_embeddings([ad.read_h5ad(tmp_path / f"{n}.h5ad") for n in ("rdkit_fp", "maccs_fp")])
    assert {k.split("__")[2] for k in m.obsm} == {"morgan_fp", "rdkit_fp", "maccs_fp"}


def test_merge_h5ad_inputs_with_repeated_cell_names(tmp_path):
    src = ad.AnnData(np.zeros((3, 1), dtype=np.float32), obs={"smiles": ["CCO", "CC(=O)O", "c1ccccc1"]})
    src.obs_names = ["c", "c", "d"]
    src.write_h5ad(tmp_path / "in.h5ad")
    for model in ("morgan_fp", "rdkit_fp"):
        _embed(tmp_path / "in.h5ad", tmp_path / f"{model}.h5ad", model, "--id-column", "smiles")
    parts = [ad.read_h5ad(tmp_path / f"{n}.h5ad") for n in ("morgan_fp", "rdkit_fp")]
    m = merge_embeddings(parts)
    for p in parts:
        (k,) = set(p.uns["embeddings"])
        np.testing.assert_array_equal(m.obsm[k], p.obsm[k])


def test_degenerate_guard_reads_the_model_from_provenance_and_reports_nan(tmp_path):
    from embpy.cli import _check_not_degenerate

    a = ad.AnnData(np.zeros((2, 1), dtype=np.float32))
    a.obsm["tors"] = np.zeros((2, 4))
    a.uns["embeddings"] = {"tors": {"provenance": {"model": "torsion_fp"}}}
    _check_not_degenerate(a, {"tors"}, {"torsion_fp"})  # custom key, exempt fingerprint: no error
    a.obsm["tors"] = np.full((2, 4), np.nan)
    with pytest.raises(SystemExit, match="no embedded id"):
        _check_not_degenerate(a, {"tors"}, set())


def test_merge_shards_of_one_model_is_a_clash_not_a_silent_drop(tmp_path):
    (tmp_path / "a.csv").write_text("smiles\nCCO\nc1ccccc1\n")
    (tmp_path / "b.csv").write_text("smiles\nCC(=O)O\nCCN\n")
    for n in "ab":
        _embed(tmp_path / f"{n}.csv", tmp_path / f"{n}.h5ad", "morgan_fp", "--id-column", "smiles")
    with pytest.raises(ValueError, match="more than one input"):
        merge_embeddings([ad.read_h5ad(tmp_path / f"{n}.h5ad") for n in "ab"])
