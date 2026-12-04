"""Slides that share a Sample ID are aggregated and analysed as one sample."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mosaic.gpu_queue import gpu_queue
from mosaic.ui import pipeline
from mosaic.ui.app import analyze_slides, set_cancer_subtype_maps


def _upload(name):
    f = Mock()
    f.name = name
    return f


def _settings(slides, sample_ids, sexes):
    n = len(slides)
    return pd.DataFrame(
        {
            "Slide": [Path(s).name for s in slides],
            "Site Type": ["Primary"] * n,
            "Sex": sexes,
            "Tissue Site": ["Lung"] * n,
            "Cancer Subtype": ["LUAD"] * n,
            "Segmentation Config": ["Biopsy"] * n,
            "Sample ID": sample_ids,
        }
    )


@pytest.fixture
def grouped(mocker, mock_model_cache, mock_cancer_subtype_maps, temp_output_dir):
    """Patch the model-facing steps; return the mocks and a runner."""
    set_cancer_subtype_maps(*mock_cancer_subtype_maps)
    mocker.patch("mosaic.ui.app.create_user_directory", return_value=temp_output_dir)
    mocker.patch.object(pipeline, "load_all_models", return_value=mock_model_cache)
    no_tissue = set()

    def extract(slide_path, **kwargs):
        name = Path(getattr(slide_path, "name", slide_path)).name
        if name in no_tissue:
            return None, None, None
        return Image.new("RGB", (8, 8)), np.ones((4, 3)), np.zeros((4, 2))

    def aggregate(features, coords, sample_ids):
        return {sample_ids[0]: (np.concatenate(features), None)}

    def infer(**kwargs):
        return (
            pd.DataFrame({"Confidence": [0.9]}, index=pd.Index(["LUAD"])),
            pd.DataFrame(
                {
                    "Cancer Subtype": ["LUAD"],
                    "Biomarker": ["EGFR"],
                    "Prob. Present": [0.5],
                }
            ),
        )

    m = Mock()
    m.no_tissue = no_tissue
    m.extract = mocker.patch.object(
        pipeline, "extract_slide_features", side_effect=extract
    )
    m.aggregate = mocker.patch.object(
        pipeline, "aggregate_sample_features", side_effect=aggregate
    )
    m.infer = mocker.patch.object(
        pipeline, "run_inference_from_features", side_effect=infer
    )
    m.analyze = mocker.patch.object(
        pipeline,
        "analyze_slide",
        side_effect=lambda **kw: (Image.new("RGB", (8, 8)), *infer()),
    )
    m.tcga_save = mocker.patch.object(pipeline, "save_analysis_results")
    m.user_save = mocker.patch("mosaic.user_results.save_analysis_results")
    m.warning = mocker.patch.object(pipeline.gr, "Warning")

    def run(slides, settings):
        outs = list(
            analyze_slides(
                [_upload(s) for s in slides],
                settings,
                "Primary",
                "Male",
                "Lung",
                "LUAD",
                "",
                "Biopsy",
                temp_output_dir,
            )
        )
        return outs[-1]

    m.run = run
    return m


def _paladin(final):
    table = final[5]
    return table.get("value", table) if isinstance(table, dict) else table


def test_grouped_sample_is_aggregated_labelled_and_saved(grouped):
    slides = ["a.svs", "b.svs", "c.svs"]
    final = grouped.run(
        slides, _settings(slides, ["P1", "P1", "P2"], ["Male", "Female", "Male"])
    )

    # P1: both slides extracted and aggregated once; P2 analysed on its own
    assert grouped.extract.call_count == 2
    grouped.aggregate.assert_called_once()
    assert len(grouped.aggregate.call_args.args[0]) == 2
    assert grouped.analyze.call_count == 1
    # P1 uses its first row's settings, and the Sex conflict is reported
    from mosaic.inference.data import encode_sex

    assert grouped.infer.call_args.kwargs["sex_idx"] == encode_sex("Male")
    assert encode_sex("Male") != encode_sex("Female")
    assert any(
        "P1" in str(c.args[0]) and "Sex" in str(c.args[0])
        for c in grouped.warning.call_args_list
    )

    paladin = _paladin(final)
    assert set(paladin["Slide"]) == {"P1", "P2"}
    assert len(final[1]) == 3  # every slide's mask is shown

    # one My Results entry per sample; the grouped one names its slides
    saved = {c.kwargs["slide_name"]: c.kwargs for c in grouped.user_save.call_args_list}
    assert set(saved) == {"P1 (2 slides)", "c.svs"}
    p1 = saved["P1 (2 slides)"]
    assert p1["settings"]["sample_id"] == "P1"
    assert p1["settings"]["slides"] == ["a.svs", "b.svs"]
    assert p1["settings"]["sex"] == "Male"
    assert p1["slide_id"] == ""
    assert "slides_without_tissue" not in p1["settings"]
    assert p1["provenance"]
    assert p1["slide_mask"] is not None
    assert p1["paladin_results"] is not None

    assert not gpu_queue._running  # GPU slot released


def test_slide_without_tissue_is_left_out_and_reported(grouped):
    grouped.no_tissue.add("b.svs")
    slides = ["a.svs", "b.svs"]
    grouped.run(slides, _settings(slides, ["P1", "P1"], ["Male", "Male"]))

    assert len(grouped.aggregate.call_args.args[0]) == 1
    assert any("b.svs" in str(c.args[0]) for c in grouped.warning.call_args_list)
    (save,) = grouped.user_save.call_args_list
    assert save.kwargs["settings"]["slides"] == ["a.svs"]
    assert save.kwargs["settings"]["slides_without_tissue"] == ["b.svs"]
    assert save.kwargs["slide_name"] == "P1 (1 slide)"


def test_sample_without_any_tissue_is_reported_not_saved(grouped):
    grouped.no_tissue.update({"a.svs", "b.svs"})
    slides = ["a.svs", "b.svs"]
    grouped.run(slides, _settings(slides, ["P1", "P1"], ["Male", "Male"]))

    grouped.aggregate.assert_not_called()
    grouped.infer.assert_not_called()
    grouped.user_save.assert_not_called()
    assert any(
        "P1" in str(c.args[0]) and "no results" in str(c.args[0])
        for c in grouped.warning.call_args_list
    )
    assert not gpu_queue._running


def test_grouped_tcga_slides_are_not_written_to_the_tcga_cache(
    grouped, mocker, tmp_path
):
    """The cache is per slide; a sample's result must never be stored under
    one of its slides, or a later single-slide run would get it."""
    mocker.patch.object(pipeline, "get_tcga_cache_directory", return_value=tmp_path)
    slides = [
        str(tmp_path / "uuid-1" / "TCGA-AA-0001-01Z-00-DX1.uuid-1.svs"),
        str(tmp_path / "uuid-2" / "TCGA-AA-0001-01Z-00-DX2.uuid-2.svs"),
    ]
    grouped.run(slides, _settings(slides, ["P1", "P1"], ["Male", "Male"]))

    grouped.aggregate.assert_called_once()
    grouped.tcga_save.assert_not_called()
    grouped.user_save.assert_called_once()
