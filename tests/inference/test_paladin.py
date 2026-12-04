"""Unit tests for mosaic.inference.paladin module."""

import csv
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.data_directory import PALADIN_ATS_MODEL_MAP
from mosaic.inference.paladin import (
    UsageError,
    load_aeon_scores,
    load_model_map,
    select_cancer_subtypes,
    logits_to_point_estimates,
)
import torch


class TestLoadModelMap:
    """Test load_model_map function."""

    @pytest.fixture
    def temp_model_map_csv(self):
        """Create a temporary model map CSV file."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".csv") as f:
            writer = csv.writer(f)
            writer.writerow(["cancer_subtype", "target_name", "model_path"])
            writer.writerow(["LUAD", "PD-L1", "/path/to/luad_pdl1.pkl"])
            writer.writerow(["LUAD", "EGFR", "/path/to/luad_egfr.pkl"])
            writer.writerow(["BRCA", "HER2", "/path/to/brca_her2.pkl"])
            writer.writerow(["COAD", "MSI_TYPE", "/path/to/coad_msi.pkl"])
            temp_path = f.name
        yield temp_path
        Path(temp_path).unlink()

    def test_load_model_map_structure(self, temp_model_map_csv):
        """Test that load_model_map returns correct structure."""
        model_map = load_model_map(temp_model_map_csv)
        assert isinstance(model_map, dict)
        assert "LUAD" in model_map
        assert "BRCA" in model_map
        assert "COAD" in model_map

    def test_load_model_map_nested_dict(self, temp_model_map_csv):
        """Test that model_map contains nested dictionaries."""
        model_map = load_model_map(temp_model_map_csv)
        assert isinstance(model_map["LUAD"], dict)
        assert "PD-L1" in model_map["LUAD"]
        assert "EGFR" in model_map["LUAD"]

    def test_load_model_map_values(self, temp_model_map_csv):
        """Test that model_map contains correct values."""
        model_map = load_model_map(temp_model_map_csv)
        assert model_map["LUAD"]["PD-L1"] == "/path/to/luad_pdl1.pkl"
        assert model_map["LUAD"]["EGFR"] == "/path/to/luad_egfr.pkl"
        assert model_map["BRCA"]["HER2"] == "/path/to/brca_her2.pkl"
        assert model_map["COAD"]["MSI_TYPE"] == "/path/to/coad_msi.pkl"

    def test_load_model_map_multiple_targets_per_subtype(self, temp_model_map_csv):
        """Test that cancer subtypes can have multiple targets."""
        model_map = load_model_map(temp_model_map_csv)
        assert len(model_map["LUAD"]) == 2

    def test_no_ats_map_means_subtype_weights(self, temp_model_map_csv):
        """Without an ATS map next to the legacy map, both modes load it as-is."""
        for weights in ("ats", "subtype"):
            model_map = load_model_map(temp_model_map_csv, weights=weights)
            assert model_map["LUAD"]["EGFR"] == "/path/to/luad_egfr.pkl"


class TestLoadModelMapWeights:
    """load_model_map with a sibling Paladin-ATS map (paladin_ats_model_map.csv)."""

    @staticmethod
    def _write(path, rows):
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(
                [["cancer_subtype", "target_name", "model_path"], *rows]
            )
        return path

    @pytest.fixture
    def model_map_csv(self, tmp_path):
        legacy = self._write(
            tmp_path / "paladin_model_map.csv",
            [
                ["LUAD", "EGFR", "sub/luad_egfr.pkl"],
                ["LUAD", "KRAS", "sub/luad_kras.pkl"],
                # Subtype without ATS coverage: ATS mode falls back
                ["GB", "IDH1", "sub/gb_idh1.pkl"],
            ],
        )
        self._write(
            tmp_path / PALADIN_ATS_MODEL_MAP,
            [
                ["LUAD", "EGFR", "ats/egfr.pkl"],
                ["LUAD", "KRAS", "ats/kras.pkl"],
                # Not in the legacy panel for LUAD: must not be added
                ["LUAD", "ALK", "ats/alk.pkl"],
            ],
        )
        return str(legacy)

    def test_default_is_ats(self, model_map_csv):
        model_map = load_model_map(model_map_csv)
        assert model_map["LUAD"] == {"EGFR": "ats/egfr.pkl", "KRAS": "ats/kras.pkl"}

    def test_subtype_mode_uses_subtype_weights(self, model_map_csv):
        model_map = load_model_map(model_map_csv, weights="subtype")
        assert model_map["LUAD"] == {
            "EGFR": "sub/luad_egfr.pkl",
            "KRAS": "sub/luad_kras.pkl",
        }

    def test_ats_falls_back_to_subtype_weights(self, model_map_csv):
        model_map = load_model_map(model_map_csv, weights="ats")
        assert model_map["GB"] == {"IDH1": "sub/gb_idh1.pkl"}

    def test_ats_never_changes_the_panel(self, model_map_csv):
        """The legacy map defines each subtype's targets; ATS only swaps weights."""
        model_map = load_model_map(model_map_csv, weights="ats")
        assert "ALK" not in model_map["LUAD"]

    def test_new_legacy_target_uses_subtype_weights(self, model_map_csv, tmp_path):
        """A target added to the legacy map later (e.g. by sync_paladin_models.py)
        is picked up without rebuilding the ATS map."""
        with open(model_map_csv, "a", newline="") as f:
            csv.writer(f).writerow(["LUAD", "MET", "sub/luad_met.pkl"])
        model_map = load_model_map(model_map_csv, weights="ats")
        assert model_map["LUAD"]["MET"] == "sub/luad_met.pkl"
        assert model_map["LUAD"]["EGFR"] == "ats/egfr.pkl"

    def test_invalid_weights_rejected(self, model_map_csv):
        with pytest.raises(ValueError, match="weights"):
            load_model_map(model_map_csv, weights="pan")


class TestLoadAeonScores:
    """Test load_aeon_scores function."""

    @pytest.fixture
    def sample_aeon_df(self):
        """Create a sample Aeon results DataFrame."""
        return pd.DataFrame(
            {
                "Cancer Subtype": ["LUAD", "BRCA", "COAD", "PRAD"],
                "Confidence": [0.85, 0.10, 0.03, 0.02],
            }
        )

    def test_load_aeon_scores_returns_dict(self, sample_aeon_df):
        """Test that load_aeon_scores returns a dictionary."""
        scores = load_aeon_scores(sample_aeon_df)
        assert isinstance(scores, dict)

    def test_load_aeon_scores_correct_mapping(self, sample_aeon_df):
        """Test that scores are correctly mapped."""
        scores = load_aeon_scores(sample_aeon_df)
        assert scores["LUAD"] == 0.85
        assert scores["BRCA"] == 0.10
        assert scores["COAD"] == 0.03
        assert scores["PRAD"] == 0.02

    def test_load_aeon_scores_all_entries(self, sample_aeon_df):
        """Test that all entries are loaded."""
        scores = load_aeon_scores(sample_aeon_df)
        assert len(scores) == 4

    def test_load_aeon_scores_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        empty_df = pd.DataFrame({"Cancer Subtype": [], "Confidence": []})
        scores = load_aeon_scores(empty_df)
        assert isinstance(scores, dict)
        assert len(scores) == 0


class TestSelectCancerSubtypes:
    """Test select_cancer_subtypes function."""

    @pytest.fixture
    def sample_scores(self):
        """Create sample Aeon scores."""
        return {
            "LUAD": 0.85,
            "BRCA": 0.10,
            "COAD": 0.03,
            "PRAD": 0.02,
        }

    def test_select_top_one_cancer_subtype(self, sample_scores):
        """Test selecting the top cancer subtype."""
        result = select_cancer_subtypes(sample_scores, k=1)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0] == "LUAD"

    def test_select_top_three_cancer_subtypes(self, sample_scores):
        """Test selecting the top three cancer subtypes."""
        result = select_cancer_subtypes(sample_scores, k=3)
        assert len(result) == 3
        assert result[0] == "LUAD"
        assert result[1] == "BRCA"
        assert result[2] == "COAD"

    def test_select_all_cancer_subtypes(self, sample_scores):
        """Test selecting all cancer subtypes."""
        result = select_cancer_subtypes(sample_scores, k=10)
        assert len(result) == 4
        assert result[0] == "LUAD"
        assert result[-1] == "PRAD"

    def test_select_default_k_value(self, sample_scores):
        """Test that default k=1 is used."""
        result = select_cancer_subtypes(sample_scores)
        assert len(result) == 1
        assert result[0] == "LUAD"

    def test_select_with_empty_scores(self):
        """Test handling of empty scores dictionary."""
        result = select_cancer_subtypes({}, k=1)
        assert isinstance(result, list)
        assert len(result) == 0


class TestLogitsToPointEstimates:
    """Test logits_to_point_estimates function."""

    def test_logits_to_point_estimates_shape(self):
        """Test that output shape is correct."""
        # logits shape: (batch_size, 2 * n_tasks)
        torch.manual_seed(42)
        batch_size = 4
        n_tasks = 5
        logits = torch.rand(batch_size, 2 * n_tasks)
        result = logits_to_point_estimates(logits)
        assert result.shape == (batch_size, n_tasks)

    def test_logits_to_point_estimates_values_in_range(self):
        """Test that point estimates are in [0, 1] range."""
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.5, 1.0, 1.0]])
        result = logits_to_point_estimates(logits)
        assert torch.all(result >= 0.0)
        assert torch.all(result <= 1.0)

    def test_logits_to_point_estimates_calculation(self):
        """Test that calculation is correct."""
        logits = torch.tensor([[2.0, 4.0]])  # alpha=2, beta=4
        result = logits_to_point_estimates(logits)
        expected = 2.0 / (2.0 + 4.0)
        assert torch.isclose(result[0, 0], torch.tensor(expected))

    def test_logits_to_point_estimates_single_batch(self):
        """Test with single batch."""
        logits = torch.tensor([[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]])
        result = logits_to_point_estimates(logits)
        assert result.shape == (1, 3)

    def test_logits_to_point_estimates_multiple_batches(self):
        """Test with multiple batches."""
        torch.manual_seed(42)
        logits = torch.rand(10, 8)  # 10 batches, 4 tasks
        result = logits_to_point_estimates(logits)
        assert result.shape == (10, 4)


class TestUsageError:
    """Test UsageError exception class."""

    def test_usage_error_is_exception(self):
        """Test that UsageError is an Exception."""
        assert issubclass(UsageError, Exception)

    def test_usage_error_can_be_raised(self):
        """Test that UsageError can be raised."""
        with pytest.raises(UsageError):
            raise UsageError("Test error message")

    def test_usage_error_message(self):
        """Test that UsageError message is preserved."""
        message = "Test error message"
        with pytest.raises(UsageError, match=message):
            raise UsageError(message)


class TestPaladinWeightsProvenance:
    """Each Paladin result row records which weights produced it."""

    @pytest.fixture
    def model_map_csv(self, tmp_path):
        rows = [
            ["cancer_subtype", "target_name", "model_path"],
            ["LUAD", "EGFR", "data/paladin/luad_egfr.pkl"],
            ["LUAD", "KRAS", "data/paladin_redo/luad_kras.pkl"],
        ]
        with (tmp_path / "paladin_model_map.csv").open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with (tmp_path / PALADIN_ATS_MODEL_MAP).open("w", newline="") as f:
            csv.writer(f).writerows(
                [
                    ["cancer_subtype", "target_name", "model_path"],
                    # Only EGFR has an ATS model; KRAS falls back to subtype weights
                    ["LUAD", "EGFR", "data/paladin_ats/EGFR__abc.model.pkl"],
                ]
            )
        return str(tmp_path / "paladin_model_map.csv")

    def _run(self, model_map_csv, weights):
        from unittest.mock import MagicMock, patch

        from mosaic.inference.paladin import run_with_models

        cache = MagicMock(aggressive_memory_mgmt=False, device="cpu")
        with (
            patch("mosaic.model_manager.load_paladin_model_for_inference"),
            patch(
                "mosaic.inference.paladin.run_model_with_preloaded", return_value=0.5
            ),
        ):
            return run_with_models(
                features=np.random.rand(10, 768).astype(np.float32),
                cancer_subtype_codes=["LUAD"],
                model_cache=cache,
                model_map_path=model_map_csv,
                paladin_weights=weights,
                num_workers=0,
            )

    def test_ats_rows_labelled_per_model(self, model_map_csv):
        df = self._run(model_map_csv, "ats")
        assert list(df.columns) == [
            "Cancer Subtype",
            "Biomarker",
            "Prob. Present",
            "Weights",
        ]
        weights = dict(zip(df["Biomarker"], df["Weights"]))
        assert weights == {
            "EGFR": "Pan-cancer (ATS)",
            "KRAS": "Subtype-specific",  # no ATS model: fallback is visible
        }

    def test_subtype_mode_rows_labelled_subtype(self, model_map_csv):
        df = self._run(model_map_csv, "subtype")
        assert set(df["Weights"]) == {"Subtype-specific"}


class TestPaladinFailuresAreVisible:
    """A biomarker model that fails must leave a row with a missing
    probability, not silently disappear from the results."""

    @pytest.fixture
    def model_map_csv(self, tmp_path):
        with (tmp_path / "paladin_model_map.csv").open("w", newline="") as f:
            csv.writer(f).writerows(
                [
                    ["cancer_subtype", "target_name", "model_path"],
                    ["LUAD", "EGFR", "data/paladin/egfr.pkl"],
                    ["LUAD", "KRAS", "data/paladin/kras.pkl"],
                ]
            )
        return str(tmp_path / "paladin_model_map.csv")

    def test_failed_model_kept_as_nan_row(self, model_map_csv):
        from unittest.mock import MagicMock, patch

        from mosaic.inference.paladin import run_with_models

        def fake_run(device, dataset, model, num_workers, batch_size):
            if model == "kras-model":
                raise RuntimeError("CUDA out of memory")
            return 0.4

        def fake_load(cache, path):
            return "kras-model" if "kras" in str(path) else "egfr-model"

        with (
            patch("mosaic.model_manager.load_paladin_model_for_inference", fake_load),
            patch("mosaic.inference.paladin.run_model_with_preloaded", fake_run),
        ):
            df = run_with_models(
                features=np.random.rand(10, 768).astype(np.float32),
                cancer_subtype_codes=["LUAD"],
                model_cache=MagicMock(aggressive_memory_mgmt=False, device="cpu"),
                model_map_path=model_map_csv,
                num_workers=0,
            )
        rows = dict(zip(df["Biomarker"], df["Prob. Present"]))
        assert set(rows) == {"EGFR", "KRAS"}
        assert rows["EGFR"] == 0.4
        assert np.isnan(rows["KRAS"])


class TestMsiGating:
    """MSI_TYPE runs first; MSI-high (>= 0.5) skips the MSS biomarkers."""

    @pytest.fixture
    def model_map_csv(self, tmp_path):
        with (tmp_path / "paladin_model_map.csv").open("w", newline="") as f:
            csv.writer(f).writerows(
                [
                    ["cancer_subtype", "target_name", "model_path"],
                    ["COAD", "MSI_TYPE", "data/paladin/msi.pkl"],
                    ["COAD", "KRAS", "data/paladin/kras.pkl"],
                    ["COAD", "APC", "data/paladin/apc.pkl"],
                ]
            )
        return str(tmp_path / "paladin_model_map.csv")

    def _run(self, model_map_csv, msi_score):
        from unittest.mock import MagicMock, patch

        from mosaic.inference.paladin import run_with_models

        def fake_run(device, dataset, model, num_workers, batch_size):
            if model == "msi" and msi_score is None:
                raise RuntimeError("MSI model failed")
            return msi_score if model == "msi" else 0.3

        def fake_load(cache, path):
            return Path(path).stem

        with (
            patch("mosaic.model_manager.load_paladin_model_for_inference", fake_load),
            patch("mosaic.inference.paladin.run_model_with_preloaded", fake_run),
        ):
            return run_with_models(
                features=np.random.rand(10, 768).astype(np.float32),
                cancer_subtype_codes=["COAD"],
                model_cache=MagicMock(aggressive_memory_mgmt=False, device="cpu"),
                model_map_path=model_map_csv,
                num_workers=0,
            )

    def test_msi_high_skips_mss_models(self, model_map_csv):
        df = self._run(model_map_csv, 0.71)
        assert list(df["Biomarker"]) == ["MSI_TYPE"]

    def test_msi_low_runs_full_panel(self, model_map_csv):
        df = self._run(model_map_csv, 0.3)
        assert list(df["Biomarker"]) == ["MSI_TYPE", "APC", "KRAS"]

    def test_threshold_is_inclusive(self, model_map_csv):
        df = self._run(model_map_csv, 0.5)
        assert list(df["Biomarker"]) == ["MSI_TYPE"]

    def test_msi_failure_skips_mss_models(self, model_map_csv):
        """With MSI status unknown, MSS-only models must not run ungated."""
        df = self._run(model_map_csv, None)
        assert list(df["Biomarker"]) == ["MSI_TYPE"]
        assert df["Prob. Present"].isna().all()

    def test_msi_failure_skips_mss_models_single_slide_path(self, model_map_csv):
        from unittest.mock import patch

        from mosaic.inference.paladin import run

        def fake_run_model(device, dataset, model_path, num_workers, batch_size):
            if "msi" in str(model_path):
                raise RuntimeError("MSI model failed")
            return 0.3

        with patch("mosaic.inference.paladin.run_model", fake_run_model):
            df = run(
                features=np.random.rand(10, 768).astype(np.float32),
                cancer_subtype_codes=["COAD"],
                model_map_path=model_map_csv,
                num_workers=0,
                use_cpu=True,
            )
        assert list(df["Biomarker"]) == ["MSI_TYPE"]


def test_stop_request_is_not_recorded_as_a_failed_model(tmp_path):
    """A cancelled run must stop, not turn every remaining model into NaN."""
    from unittest.mock import MagicMock, patch

    from mosaic.inference.paladin import run_with_models
    from mosaic.run_control import AnalysisStopped

    map_csv = tmp_path / "paladin_model_map.csv"
    with map_csv.open("w", newline="") as f:
        csv.writer(f).writerows(
            [
                ["cancer_subtype", "target_name", "model_path"],
                ["LUAD", "EGFR", "data/paladin/egfr.pkl"],
                ["LUAD", "KRAS", "data/paladin/kras.pkl"],
            ]
        )

    def stop(*args, **kwargs):
        raise AnalysisStopped("Analysis cancelled.")

    with (
        patch("mosaic.model_manager.load_paladin_model_for_inference", lambda c, p: p),
        patch("mosaic.inference.paladin.run_model_with_preloaded", stop),
        pytest.raises(AnalysisStopped),
    ):
        run_with_models(
            features=np.random.rand(10, 768).astype(np.float32),
            cancer_subtype_codes=["LUAD"],
            model_cache=MagicMock(aggressive_memory_mgmt=False, device="cpu"),
            model_map_path=str(map_csv),
            num_workers=0,
        )


def test_feature_loaders_use_no_worker_processes():
    """In-memory features: forking workers of the whole app only costs memory."""
    from unittest.mock import MagicMock, patch

    from mosaic.inference import aeon, paladin

    for module in (aeon, paladin):
        with patch.object(module, "DataLoader", side_effect=RuntimeError("stop")) as dl:
            fn = (
                module.run_with_model
                if module is aeon
                else module.run_model_with_preloaded
            )
            with pytest.raises(RuntimeError, match="stop"):
                if module is aeon:
                    fn(
                        features=np.zeros((4, 768), np.float32),
                        model=MagicMock(),
                        device="cpu",
                        num_workers=8,
                    )
                else:
                    fn("cpu", MagicMock(), MagicMock(), 8, 4)
        assert dl.call_args.kwargs["num_workers"] == 0
