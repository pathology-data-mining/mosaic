"""A run locks the inputs, can be cancelled, and always unlocks them."""

from mosaic.gpu_queue import gpu_queue


def _locked_state(ui, multi=True):
    state = {
        "analyze": ui.button("Analyze").is_enabled(),
        "sex": ui.field("Sex").is_enabled(),
        "subtype": ui.field("Cancer Subtype").is_enabled(),
        "mode": ui.page.get_by_role("radio", name="Fetch from TCGA").is_enabled(),
        # a locked File component renders no file input at all
        "upload": ui.page.locator('#slide-upload input[type="file"]').count() > 0,
        # shown only with several slides
        "settings_csv": ui.page.locator('#settings-csv input[type="file"]').count() > 0,
    }
    if not multi:
        del state["settings_csv"]
    return state


UNLOCKED = {
    "analyze": True,
    "sex": True,
    "subtype": True,
    "mode": True,
    "upload": True,
    "settings_csv": True,
}
LOCKED = {k: False for k in UNLOCKED}


def _start_held_run(ui):
    ui.upload(ui.fakes.slide("slideA.svs"), ui.fakes.slide("slideB.svs"))
    ui.select("Sex", "Female")
    ui.analyze(wait=False)
    ui.wait_running()
    ui.fakes.analysis.started.wait(10)
    ui.settle(500)


def test_inputs_are_locked_while_running_and_unlocked_after(ui):
    with ui.fakes.analysis.hold():
        _start_held_run(ui)
        assert _locked_state(ui) == LOCKED
    ui.wait_idle()
    assert _locked_state(ui) == UNLOCKED
    assert ui.paladin_rows()


def test_cancel_stops_the_run_clears_results_and_unlocks(ui):
    with ui.fakes.analysis.hold():
        _start_held_run(ui)
        ui.button("Cancel").click()
        ui.wait_idle()
    assert _locked_state(ui) == UNLOCKED
    assert ui.paladin_rows() == []
    assert ui.page.locator(".progress-text").count() == 0
    assert not gpu_queue._running  # the GPU slot was released


def test_tcga_examples_are_hidden_while_running(ui):
    ui.tcga_mode()
    ui.click_example("TCGA-86-8074-01Z-00-DX1")
    example = ui.page.get_by_role("button", name="TCGA-G2-A2ES-01Z-00-DX1")
    with ui.fakes.analysis.hold():
        ui.analyze(wait=False)
        ui.wait_running()
        ui.settle(500)
        assert not example.first.is_visible()
        assert not ui.button("Fetch Slide").is_enabled()
    ui.wait_idle()
    assert example.first.is_visible()


def test_missing_sex_is_an_error_and_leaves_inputs_unlocked(ui):
    ui.upload(ui.fakes.slide("slideA.svs"))
    ui.analyze()  # Cancer Subtype is Unknown, so Aeon needs Sex
    ui.wait_toast("Sex is required")
    assert ui.fakes.analysis.calls == []
    assert _locked_state(ui, multi=False) == {
        k: v for k, v in UNLOCKED.items() if k != "settings_csv"
    }


def test_unreadable_upload_is_rejected_with_a_reason(ui):
    ui.upload(ui.fakes.slide("unreadable.svs"))
    ui.wait_toast("not a readable slide")


def test_a_slide_without_tissue_shows_a_warning(ui, monkeypatch):
    """The analysis warns through gr.Warning only inside a web-UI event."""
    import mosaic.ui.pipeline as pipeline
    from mosaic.analysis import _warn_user

    def no_tissue(slide_path, progress=None, **_):
        _warn_user(f"No tissue detected in slide: {slide_path}")
        return None, None, None

    monkeypatch.setattr(pipeline, "analyze_slide", no_tissue)
    ui.upload(ui.fakes.slide("blank.svs"))
    ui.select("Sex", "Female")
    ui.analyze()
    ui.wait_toast("No tissue detected")
