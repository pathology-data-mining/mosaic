"""The web pipeline takes a GPU slot only when it must compute."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from PIL import Image

from mosaic import health
from mosaic.gpu_queue import gpu_queue
from mosaic.ui import pipeline
from mosaic.ui.app import analyze_slides, set_cancer_subtype_maps


def results():
    """Fresh results per call (the pipeline adds columns in place)."""
    return (
        Image.new("RGB", (10, 10)),
        pd.DataFrame({"Cancer Subtype": ["LUAD"], "Confidence": [0.9]}),
        pd.DataFrame(
            [["LUAD", "EGFR", 0.3, "Pan-cancer (ATS)"]],
            columns=["Cancer Subtype", "Biomarker", "Prob. Present", "Weights"],
        ),
    )


@pytest.fixture
def maps(mock_cancer_subtype_maps):
    set_cancer_subtype_maps(*mock_cancer_subtype_maps)


@pytest.fixture
def tcga_slide(tmp_path):
    cache = tmp_path / "tcga"
    slide = cache / "uuid-1" / "TCGA-XX.svs"
    slide.parent.mkdir(parents=True)
    slide.write_bytes(b"x")
    return cache, slide


def _run(slide, out_dir, **patches):
    settings = pd.DataFrame(
        {
            "Slide": [slide.name],
            "Site Type": ["Primary"],
            "Sex": ["Female"],
            "Tissue Site": ["Unknown"],
            "Cancer Subtype": ["Unknown"],
            "Segmentation Config": ["Biopsy"],
        }
    )
    gen = analyze_slides(
        [slide],
        settings,
        "Primary",
        "Female",
        "Unknown",
        "Unknown",
        "",
        "Biopsy",
        out_dir,
    )
    return list(gen)[-1]


def test_cached_tcga_result_never_takes_the_gpu(maps, tcga_slide, tmp_path):
    cache, slide = tcga_slide
    with (
        patch("mosaic.ui.pipeline.get_tcga_cache_directory", return_value=cache),
        patch(
            "mosaic.ui.pipeline.load_analysis_results",
            side_effect=lambda *a, **k: results(),
        ),
        patch("mosaic.ui.pipeline.analyze_slide") as analyze,
        patch.object(gpu_queue, "acquire", side_effect=AssertionError("queued")),
    ):
        _run(slide, tmp_path / "out")
    analyze.assert_not_called()


def test_cached_run_on_t4_leaves_shared_models_alone(maps, tcga_slide, tmp_path):
    """Another run may be using the T4 global models while this one is served."""
    cache, slide = tcga_slide
    shared = MagicMock()
    with (
        patch.object(pipeline, "IS_T4_GPU", True),
        patch.object(pipeline, "_global_model_cache", shared),
        patch("mosaic.ui.pipeline.get_tcga_cache_directory", return_value=cache),
        patch(
            "mosaic.ui.pipeline.load_analysis_results",
            side_effect=lambda *a, **k: results(),
        ),
    ):
        _run(slide, tmp_path / "out")
    shared.cleanup_paladin.assert_not_called()


def test_computing_run_takes_and_releases_a_slot(maps, tcga_slide, tmp_path):
    _, slide = tcga_slide
    seen = []

    def analyze(**kwargs):
        seen.append(len(gpu_queue.status()["running"]))
        return results()

    with patch("mosaic.ui.pipeline.analyze_slide", side_effect=analyze):
        _run(slide, tmp_path / "out")
    assert seen == [1]  # held the GPU while computing
    assert gpu_queue.status()["running"] == []  # and released it


def test_failed_gpu_run_releases_slot_and_checks_cuda(maps, tcga_slide, tmp_path):
    _, slide = tcga_slide
    with (
        patch("mosaic.ui.pipeline.analyze_slide", side_effect=RuntimeError("boom")),
        patch.object(health, "handle_analysis_error") as handle,
        pytest.raises(RuntimeError, match="boom"),
    ):
        _run(slide, tmp_path / "out")
    handle.assert_called_once()
    assert gpu_queue.status()["running"] == []


def test_masks_from_concurrent_runs_do_not_collide(maps, tcga_slide, tmp_path):
    _, slide = tcga_slide
    with patch(
        "mosaic.ui.pipeline.analyze_slide", side_effect=lambda *a, **k: results()
    ):
        a = _run(slide, tmp_path / "a")[1][0][0]
        b = _run(slide, tmp_path / "b")[1][0][0]
    assert a != b


def test_healthz_reports_unhealthy():
    import asyncio

    from mosaic.ui.app import _healthz

    health._reset_for_tests()
    assert asyncio.run(_healthz(None)).status_code == 200
    health.mark_unhealthy("test")
    try:
        resp = asyncio.run(_healthz(None))
        assert resp.status_code == 503 and b"test" in resp.body
    finally:
        health._reset_for_tests()
