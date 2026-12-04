"""Unit tests for mosaic.inference.aeon module."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mosaic.inference.aeon import CANCER_TYPES_TO_DROP
from mosaic.inference.data import (
    CANCER_TYPE_TO_INT_MAP,
    INT_TO_CANCER_TYPE_MAP,
)


class TestAeonConstants:
    """Test constants defined in aeon module."""

    def test_cancer_types_to_drop_is_list(self):
        """Test that CANCER_TYPES_TO_DROP is a list."""
        assert isinstance(CANCER_TYPES_TO_DROP, list)

    def test_cancer_types_to_drop_has_entries(self):
        """Test that CANCER_TYPES_TO_DROP has entries."""
        assert len(CANCER_TYPES_TO_DROP) > 0

    def test_cancer_types_to_drop_are_strings(self):
        """Test that all cancer types are strings."""
        for cancer_type in CANCER_TYPES_TO_DROP:
            assert isinstance(cancer_type, str)

    def test_cancer_types_to_drop_are_valid(self):
        """Test that all cancer types to drop are valid cancer type codes."""
        # They should all be uppercase alphanumeric codes
        for cancer_type in CANCER_TYPES_TO_DROP:
            assert cancer_type.isupper()
            assert len(cancer_type) >= 2
            assert len(cancer_type) <= 10

    def test_cancer_types_to_drop_contains_expected_types(self):
        """Test that specific cancer types are in the drop list."""
        # Check that some known cancer types to drop are in the list
        expected_types = ["UDMN", "CUP", "NOT"]
        for cancer_type in expected_types:
            assert cancer_type in CANCER_TYPES_TO_DROP

    def test_cancer_type_maps_available(self):
        """Test that cancer type maps are available."""
        assert CANCER_TYPE_TO_INT_MAP is not None
        assert INT_TO_CANCER_TYPE_MAP is not None
        assert len(CANCER_TYPE_TO_INT_MAP) > 0
        assert len(INT_TO_CANCER_TYPE_MAP) > 0

    def test_batch_size_constant(self):
        """Test that BATCH_SIZE constant is defined."""
        from mosaic.inference.aeon import BATCH_SIZE

        assert isinstance(BATCH_SIZE, int)
        assert BATCH_SIZE > 0

    def test_num_workers_constant(self):
        """Test that NUM_WORKERS constant is defined."""
        from mosaic.inference.aeon import NUM_WORKERS

        assert isinstance(NUM_WORKERS, int)
        assert NUM_WORKERS > 0


class TestRunWithModel:
    """Aeon inference math with a stub model and the real class list."""

    DATA = Path(__file__).resolve().parents[2] / "data"

    def _run(self, monkeypatch, sex=None, tissue_site_idx=None, metastatic=False):
        import json

        import torch

        from mosaic.inference import aeon

        monkeypatch.setattr(aeon, "get_data_directory", lambda: self.DATA)
        hist = json.loads(
            (self.DATA / "metadata" / "target_dict.tsv").read_text().replace("'", '"')
        )["histologies"]
        seen = {}

        class StubAeon(torch.nn.Module):
            def forward(self, batch):
                seen.update(batch)
                logits = torch.zeros(1, len(hist))
                logits[0, hist.index("CUP")] = 50.0  # dropped class: must be masked
                logits[0, hist.index("HGSOC")] = 5.0
                logits[0, hist.index("LUAD")] = 3.0
                return {
                    "logits": logits,
                    "whole_part_representation": torch.zeros(1, 8),
                }

        df, emb = aeon.run_with_model(
            np.random.rand(30, 768).astype(np.float32),
            StubAeon(),
            torch.device("cpu"),
            metastatic=metastatic,
            num_workers=0,
            sex=sex,
            tissue_site_idx=tissue_site_idx,
        )
        return df, seen, hist

    def test_probabilities_sorted_and_dropped_classes_masked(self, monkeypatch):
        df, _, hist = self._run(monkeypatch)
        assert list(df.columns) == ["Cancer Subtype", "Confidence"]
        assert len(df) == len(hist)
        assert abs(df["Confidence"].sum() - 1.0) < 1e-5
        assert df["Confidence"].is_monotonic_decreasing
        assert df.iloc[0]["Cancer Subtype"] == "HGSOC"
        conf = dict(zip(df["Cancer Subtype"], df["Confidence"]))
        assert conf["CUP"] < 1e-6

    def test_sex_and_tissue_site_reach_the_model(self, monkeypatch):
        _, seen, _ = self._run(monkeypatch, sex=0, tissue_site_idx=5, metastatic=True)
        # Male encodes to 0 and must still be passed (one-hot), not dropped
        assert seen["SEX"].tolist()[0] == [1.0, 0.0, 0.0]
        assert seen["TISSUE_SITE"][0].argmax().item() == 5
        assert seen["site"] == ["Metastasis"]

    def test_no_metadata_inputs_when_not_given(self, monkeypatch):
        _, seen, _ = self._run(monkeypatch)
        assert "SEX" not in seen and "TISSUE_SITE" not in seen
