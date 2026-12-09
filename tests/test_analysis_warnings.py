"""User-facing warnings from the analysis, in the web UI and the CLI."""

from mosaic import analysis


def _context(blocks, event_id):
    import types

    module = types.ModuleType("gradio.context")
    module.LocalContext = types.SimpleNamespace(
        blocks=types.SimpleNamespace(get=lambda default=None: blocks),
        event_id=types.SimpleNamespace(get=lambda default=None: event_id),
    )
    return module


def test_no_tissue_warning_is_a_toast_only_inside_a_web_ui_event(mocker, monkeypatch):
    """Outside an event (the CLI) gr.Warning prints a stray UserWarning."""
    import sys

    gr = mocker.patch.object(analysis, "gr")
    logger = mocker.patch.object(analysis, "logger")

    monkeypatch.setitem(sys.modules, "gradio.context", _context(None, None))
    analysis._warn_user("No tissue detected in slide: x.svs")
    gr.Warning.assert_not_called()
    logger.warning.assert_called_once()

    monkeypatch.setitem(sys.modules, "gradio.context", _context(object(), "event-1"))
    analysis._warn_user("No tissue detected in slide: x.svs")
    gr.Warning.assert_called_once()
