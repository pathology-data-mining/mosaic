"""Browser (Playwright) tests of the real Gradio app, models and GDC faked.

The server is the session-wide ``gradio_server`` from ``integration/conftest.py``.
Handlers look up the pipeline's model-facing functions at call time, so each
test patches them with fakes here:

- ``analyze_slide`` returns small, slide-specific results; ``fakes.analysis.hold()``
  keeps a run going (reporting progress, so Cancel works) until released.
- The TCGA fetch writes a tiny file into a temporary TCGA cache, as GDC would.
- User storage (My Files / My Results) is a fresh temporary directory per test.

Chromium must be installed (``uv run playwright install chromium``); without
it the tests are skipped, except in CI where that is a failure.
"""

import os
from pathlib import Path

import pytest

from ui_support import UI, Fakes


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    import mosaic.data_directory as data_directory
    import mosaic.tcga as tcga
    import mosaic.ui.app as app
    import mosaic.ui.pipeline as pipeline
    import mosaic.ui.utils as ui_utils
    import mosaic.user_storage as user_storage

    f = Fakes(tmp_path)
    unreadable = lambda path: (  # noqa: E731
        f"{Path(str(path)).name} is not a readable slide."
        if "unreadable" in str(path)
        else None
    )
    for module in (app, pipeline):
        monkeypatch.setattr(module, "slide_read_error", unreadable)
    monkeypatch.setattr(pipeline, "analyze_slide", f.analysis)
    monkeypatch.setattr(pipeline, "load_all_models", lambda **_: MagicMock())
    monkeypatch.setattr(pipeline, "extract_slide_features", f.extract_slide_features)
    monkeypatch.setattr(
        pipeline, "aggregate_sample_features", f.aggregate_sample_features
    )
    monkeypatch.setattr(
        pipeline, "run_inference_from_features", f.run_inference_from_features
    )
    monkeypatch.setattr(pipeline, "upload_results_to_hf", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "get_tcga_cache_directory", lambda: f.tcga_dir)
    monkeypatch.setattr(data_directory, "_TCGA_CACHE_DIR", f.tcga_dir)
    oncotree = lambda code: {"LUAD": "Lung Adenocarcinoma"}.get(
        code, code
    )  # noqa: E731
    monkeypatch.setattr(pipeline, "get_oncotree_code_name", oncotree)
    monkeypatch.setattr(ui_utils, "get_oncotree_code_name", oncotree)
    monkeypatch.setattr(app, "fetch_slide", f.fetch_slide)
    monkeypatch.setattr(app, "get_case_metadata", f.get_case_metadata)
    monkeypatch.setattr(app, "download_results_from_hf", lambda *a, **k: False)
    monkeypatch.setattr(tcga, "query_slide_uuid", f.query_slide_uuid)
    monkeypatch.setattr(tcga, "load_metadata_cache", lambda *a, **k: None)
    monkeypatch.setattr(user_storage, "USER_STORAGE_BASE", f.storage)
    return f


# --------------------------------------------------------------------------
# Browser
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def chromium():
    try:
        from playwright.sync_api import sync_playwright

        pw = sync_playwright().start()
        browser = pw.chromium.launch()
    except Exception as exc:  # pylint: disable=broad-except
        if os.environ.get("CI"):
            raise
        pytest.skip(f"Chromium for Playwright is not available: {exc}")
    yield browser
    browser.close()
    pw.stop()


@pytest.fixture
def ui(request, chromium, gradio_server, fakes):
    """The app open in a fresh browser context, as ``UI`` helpers."""
    context = chromium.new_context(
        viewport={"width": 1400, "height": 1000}, accept_downloads=True
    )
    page = context.new_page()
    page.set_default_timeout(20_000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    app = UI(page, gradio_server["url"], fakes)
    app.open(errors)
    yield app
    report = getattr(request.node, "rep_call", None)
    if report is not None and report.failed:
        SCREENSHOTS.mkdir(exist_ok=True)
        page.screenshot(path=SCREENSHOTS / f"{request.node.name}.png", full_page=True)
    context.close()
    assert not errors, f"JavaScript errors in the page: {errors}"


SCREENSHOTS = Path(__file__).parent / "screenshots"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Expose the test's outcome to the ``ui`` fixture (for screenshots)."""
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        item.rep_call = report
