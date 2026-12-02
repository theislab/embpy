"""Tests for embpy.models.structure_models.Boltz2Wrapper."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

boltz = pytest.importorskip("boltz")


class TestBoltz2WrapperInit:
    def test_default_output_type(self):
        from embpy.models.structure_models import Boltz2Wrapper

        wrapper = Boltz2Wrapper()
        assert wrapper.output_type == "single"
        assert wrapper.model_type == "protein"

    def test_custom_output_type(self):
        from embpy.models.structure_models import Boltz2Wrapper

        wrapper = Boltz2Wrapper(output_type="pairwise")
        assert wrapper.output_type == "pairwise"

    def test_both_output_type(self):
        from embpy.models.structure_models import Boltz2Wrapper

        wrapper = Boltz2Wrapper(output_type="both")
        assert wrapper.output_type == "both"

    def test_pooling_strategies(self):
        from embpy.models.structure_models import Boltz2Wrapper

        wrapper = Boltz2Wrapper()
        assert "mean" in wrapper.available_pooling_strategies
        assert "max" in wrapper.available_pooling_strategies
        assert "cls" in wrapper.available_pooling_strategies


class TestBoltz2WrapperEmbed:
    @pytest.fixture
    def mock_wrapper(self):
        from embpy.models.structure_models import Boltz2Wrapper

        wrapper = Boltz2Wrapper(output_type="single")
        wrapper.device = torch.device("cpu")

        n_tokens = 20
        token_s = 384
        token_z = 128

        mock_model = MagicMock()
        mock_model.return_value = {
            "s": torch.randn(1, n_tokens, token_s),
            "z": torch.randn(1, n_tokens, n_tokens, token_z),
            "pdistogram": torch.randn(1, n_tokens, n_tokens, 64),
        }
        wrapper._boltz_model = mock_model
        wrapper.model = mock_model
        wrapper.recycling_steps = 1

        mock_feats = {
            "token_pad_mask": torch.ones(1, n_tokens),
        }
        wrapper._prepare_input = MagicMock(return_value=mock_feats)

        return wrapper

    def test_single_output_shape(self, mock_wrapper):
        emb = mock_wrapper.embed("MKWVTFISLLFLFSSAYS", pooling_strategy="mean")
        assert emb.shape == (384,)
        assert emb.dtype == np.float32

    def test_pairwise_output_shape(self, mock_wrapper):
        mock_wrapper.output_type = "pairwise"
        emb = mock_wrapper.embed("MKWVTFISLLFLFSSAYS", pooling_strategy="mean")
        assert emb.shape == (128,)

    def test_both_output_shape(self, mock_wrapper):
        mock_wrapper.output_type = "both"
        emb = mock_wrapper.embed("MKWVTFISLLFLFSSAYS", pooling_strategy="mean")
        assert emb.shape == (384 + 128,)

    def test_max_pooling(self, mock_wrapper):
        emb = mock_wrapper.embed("MKWVTFISLLFLFSSAYS", pooling_strategy="max")
        assert emb.shape == (384,)

    def test_cls_pooling(self, mock_wrapper):
        emb = mock_wrapper.embed("MKWVTFISLLFLFSSAYS", pooling_strategy="cls")
        assert emb.shape == (384,)

    def test_none_pooling(self, mock_wrapper):
        emb = mock_wrapper.embed("MKWVTFISLLFLFSSAYS", pooling_strategy="none")
        assert emb.ndim == 2
        assert emb.shape[1] == 384

    def test_output_type_override(self, mock_wrapper):
        emb = mock_wrapper.embed("MKWVTFISLLFLFSSAYS", output_type="pairwise")
        assert emb.shape == (128,)


class TestBoltz2WrapperBatch:
    @pytest.fixture
    def mock_wrapper(self):
        from embpy.models.structure_models import Boltz2Wrapper

        wrapper = Boltz2Wrapper()
        wrapper.device = torch.device("cpu")

        n_tokens = 15
        mock_model = MagicMock()
        mock_model.return_value = {
            "s": torch.randn(1, n_tokens, 384),
            "z": torch.randn(1, n_tokens, n_tokens, 128),
            "pdistogram": torch.randn(1, n_tokens, n_tokens, 64),
        }
        wrapper._boltz_model = mock_model
        wrapper.model = mock_model
        wrapper.recycling_steps = 1
        wrapper._prepare_input = MagicMock(
            return_value={
                "token_pad_mask": torch.ones(1, n_tokens),
            }
        )

        return wrapper

    def test_batch_returns_list(self, mock_wrapper):
        results = mock_wrapper.embed_batch(["MKTAYIAKQRQISFVK", "MKWVTFISLLFLFSSAYS"])
        assert len(results) == 2
        assert all(isinstance(r, np.ndarray) for r in results)

    def test_batch_failure_raises(self, mock_wrapper):
        """A failed sequence must not turn into a placeholder vector that passes for an embedding."""
        mock_wrapper._prepare_input = MagicMock(side_effect=RuntimeError("test error"))
        with pytest.raises(RuntimeError, match="sequence 0: test error"):
            mock_wrapper.embed_batch(["MKTAYIAKQRQISFVK"])


class TestBoltz2WrapperRealPaths:
    """Paths the mocks above skip: load arguments and the input YAML handed to boltz."""

    def test_load_runs_trunk_without_structure_or_heads(self, tmp_path):
        from embpy.models.structure_models import Boltz2Wrapper

        cache = tmp_path / "boltz"  # not created yet: load() must create it before downloading

        def download(path):
            assert path.is_dir()
            (path / "boltz2_conf.ckpt").touch()

        model = MagicMock()
        with (
            patch("boltz.main.get_cache_path", return_value=str(cache)),
            patch("boltz.main.download_boltz2", side_effect=download),
            patch("boltz.model.models.boltz2.Boltz2.load_from_checkpoint", return_value=model) as load,
        ):
            Boltz2Wrapper().load(torch.device("cpu"))
        kw = load.call_args.kwargs
        assert kw["run_trunk_and_structure"] is True  # False skips the trunk: all-zero embeddings
        assert kw["skip_run_structure"] is True
        assert model.confidence_prediction is False

    def test_single_sequence_input_declares_empty_msa(self, tmp_path):
        from embpy.models.structure_models import Boltz2Wrapper

        seen = {}

        def capture(data, **_):
            seen["yaml"] = data[0].read_text()
            raise RuntimeError("stop")

        wrapper = Boltz2Wrapper()
        wrapper._cache_dir = tmp_path
        with patch("boltz.main.process_inputs", side_effect=capture), pytest.raises(RuntimeError):
            wrapper._prepare_input("MKTAYIAKQRQISFVK")
        assert "msa: empty" in seen["yaml"]

    def test_prepare_input_uses_the_boltz2_data_module(self, tmp_path):
        from embpy.models.structure_models import Boltz2Wrapper

        wrapper = Boltz2Wrapper()
        wrapper._cache_dir = tmp_path
        wrapper._ccd_path = tmp_path / "ccd.pkl"
        with (
            patch("boltz.main.process_inputs"),
            patch("boltz.data.types.Manifest.load"),
            patch(
                "boltz.data.module.inferencev2.Boltz2InferenceDataModule", side_effect=RuntimeError("v2 module")
            ) as dm,
            pytest.raises(RuntimeError, match="v2 module"),
        ):
            wrapper._prepare_input("MKTAYIAKQRQISFVK")
        dm.assert_called_once()
