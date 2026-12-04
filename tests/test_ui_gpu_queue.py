"""The web pipeline takes a GPU slot only when it must compute."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from PIL import Image

from mosaic import health
from mosaic.gpu_queue import gpu_queue
from mosaic.ui import pipeline
from mosaic import run_control as run_control_mod
from mosaic.run_control import RunControl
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
    ok = asyncio.run(_healthz(None))
    assert ok.status_code == 200 and b"mosaic_commit" in ok.body
    health.mark_unhealthy("test")
    try:
        resp = asyncio.run(_healthz(None))
        assert resp.status_code == 503 and b"test" in resp.body
    finally:
        health._reset_for_tests()


class _Recorder(RunControl):
    made = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _Recorder.made.append(self)


@pytest.fixture
def recorder(monkeypatch):
    _Recorder.made = []
    monkeypatch.setattr("mosaic.ui.pipeline.RunControl", _Recorder)
    return _Recorder


def test_cancel_mid_analysis_stops_and_frees_gpu(maps, tcga_slide, tmp_path, recorder):
    import gradio as gr

    _, slide = tcga_slide

    def analyze(**kwargs):
        recorder.made[-1].cancel()  # user clicks Cancel
        kwargs["progress"](0.5, desc="Extracting features")  # next stage check
        pytest.fail("analysis continued after cancel")

    with (
        patch("mosaic.ui.pipeline.analyze_slide", side_effect=analyze),
        pytest.raises(gr.Error, match="cancelled"),
    ):
        _run(slide, tmp_path / "out")
    assert gpu_queue.status()["running"] == []


def test_run_budget_returns_finished_samples_with_note(
    maps, tmp_path, recorder, monkeypatch
):
    slides = []
    for name in ("a.svs", "b.svs"):
        path = tmp_path / name
        path.write_bytes(b"x")
        slides.append(path)
    settings = pd.DataFrame(
        {
            "Slide": [s.name for s in slides],
            "Site Type": ["Primary"] * 2,
            "Sex": ["Female"] * 2,
            "Tissue Site": ["Unknown"] * 2,
            "Cancer Subtype": ["Unknown"] * 2,
            "Segmentation Config": ["Biopsy"] * 2,
        }
    )
    monkeypatch.setattr(run_control_mod, "MAX_RUN_SEC", 0.0)
    original_init = _Recorder.__init__

    def tiny_budget(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.max_run_sec = 0.0

    monkeypatch.setattr(_Recorder, "__init__", tiny_budget)
    with (
        patch("mosaic.ui.pipeline.analyze_slide", side_effect=lambda **k: results()),
        patch("mosaic.ui.pipeline.load_all_models", return_value=MagicMock()),
    ):
        final = list(
            analyze_slides(
                slides,
                settings,
                "Primary",
                "Female",
                "Unknown",
                "Unknown",
                "",
                "Biopsy",
                tmp_path / "out",
            )
        )[-1]
    note = final[6]["value"]
    assert "Stopped after 1 of 2 samples" in note
    assert len(final[1]) == 1  # the finished sample's mask is returned


def test_slide_cap(maps, tcga_slide, tmp_path, monkeypatch):
    import gradio as gr

    _, slide = tcga_slide
    monkeypatch.setattr(run_control_mod, "MAX_SLIDES_PER_RUN", 0)
    _run_patched = patch(
        "mosaic.ui.pipeline.analyze_slide", side_effect=lambda **k: results()
    )
    with _run_patched:
        _run(slide, tmp_path / "ok")  # 0 = no limit
    monkeypatch.setattr(run_control_mod, "MAX_SLIDES_PER_RUN", 1)
    with pytest.raises(gr.Error, match="at most 1 slides"):
        list(
            analyze_slides(
                [slide, slide],
                None,
                "Primary",
                "Female",
                "Unknown",
                "Unknown",
                "",
                "Biopsy",
                tmp_path / "out",
            )
        )


def test_result_computed_while_waiting_is_reused(maps, tcga_slide, tmp_path):
    """Two users, same slide and settings: the second reuses the first's result."""
    cache, slide = tcga_slide
    lookups = iter([None, results()])  # miss before the GPU wait, hit after
    with (
        patch("mosaic.ui.pipeline.get_tcga_cache_directory", return_value=cache),
        patch(
            "mosaic.ui.pipeline.load_analysis_results",
            side_effect=lambda *a, **k: next(lookups),
        ),
        patch("mosaic.ui.pipeline.analyze_slide") as analyze,
    ):
        _run(slide, tmp_path / "out")
    analyze.assert_not_called()
    assert gpu_queue.status()["running"] == []


def test_shared_t4_models_loaded_while_waiting_are_reused(maps, tcga_slide, tmp_path):
    _, slide = tcga_slide
    shared = MagicMock()

    def acquire(*args, **kwargs):
        pipeline._global_model_cache = shared  # loaded by the run ahead of us
        return gpu_queue.__class__.acquire(gpu_queue, *args, **kwargs)

    seen = []
    with (
        patch.object(pipeline, "IS_T4_GPU", True),
        patch.object(pipeline, "_global_model_cache", None),
        patch.object(gpu_queue, "acquire", side_effect=acquire),
        patch("mosaic.ui.pipeline.load_all_models") as load,
        patch(
            "mosaic.ui.pipeline.analyze_slide",
            side_effect=lambda **k: seen.append(k["model_cache"]) or results(),
        ),
    ):
        _run(slide, tmp_path / "out")
    load.assert_not_called()
    assert seen == [shared]


def test_no_new_gpu_work_while_restarting(maps, tcga_slide, tmp_path):
    import gradio as gr

    _, slide = tcga_slide
    health.mark_unhealthy("test")
    try:
        with (
            patch("mosaic.ui.pipeline.analyze_slide") as analyze,
            pytest.raises(gr.Error, match="restarting"),
        ):
            _run(slide, tmp_path / "out")
        analyze.assert_not_called()
    finally:
        health._reset_for_tests()


def test_result_files_are_unique_per_run(maps, tcga_slide, tmp_path):
    _, slide = tcga_slide
    out = tmp_path / "same_session"
    with patch("mosaic.ui.pipeline.analyze_slide", side_effect=lambda **k: results()):
        first = _run(slide, out)[7]
        second = _run(slide, out)[7]
    path = lambda b: b.value["path"] if isinstance(b.value, dict) else b.value
    assert path(first) != path(second)


def test_fetched_slide_matching():
    """Analyze in TCGA mode refuses an ID that is not the fetched slide."""
    from mosaic.ui.app import fetched_slide_matches

    path = "/cache/d65c5d21-6333-4a9e-9a2a-139a122a3c8a/TCGA-AZ-4313-01Z-00-DX1.5e7ecf69-d1fd-4997-9dcc-ab8e9f10b423.svs"
    assert fetched_slide_matches("TCGA-AZ-4313-01Z-00-DX1", path)
    assert fetched_slide_matches(" tcga-az-4313-01z-00-dx1 ", path)
    assert fetched_slide_matches("d65c5d21-6333-4a9e-9a2a-139a122a3c8a", path)
    assert not fetched_slide_matches("TCGA-HU-A4GJ-01Z-00-DX1", path)
    assert not fetched_slide_matches("TCGA-AZ-4313", path)  # partial barcode
    assert not fetched_slide_matches("", path)
    assert not fetched_slide_matches("TCGA-AZ-4313-01Z-00-DX1", None)
