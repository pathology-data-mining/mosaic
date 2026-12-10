"""Pytest configuration and fixtures."""

import sys
from unittest.mock import MagicMock


# Create mock component that tracks visible attribute
class MockComponent(MagicMock):
    """Mock Gradio component that tracks visible attribute."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visible = kwargs.get("visible", True)
        # Capture datatype explicitly so tests can assert it is a list (not the
        # Gradio default string "str").  Without an explicit list Gradio 6 creates
        # a circular Svelte reactive dependency that freezes the browser for ~420 s.
        self.datatype = kwargs.get("datatype", "str")


# Create mock for gradio with Error class
class GradioMock(MagicMock):
    """Mock for gradio that supports Error and Warning classes."""

    Error = Exception

    @staticmethod
    def Warning(msg):
        """Mock Warning that accepts a message."""
        return None

    @staticmethod
    def DownloadButton(*args, **kwargs):
        """Mock DownloadButton that tracks visible attribute."""
        return MockComponent(*args, **kwargs)

    @staticmethod
    def DataFrame(*args, **kwargs):
        """Mock DataFrame that tracks visible attribute."""
        return MockComponent(*args, **kwargs)

    @staticmethod
    def Dataframe(*args, **kwargs):
        """Mock Dataframe (lowercase-f alias) that tracks visible attribute."""
        return MockComponent(*args, **kwargs)

    @staticmethod
    def Label(*args, **kwargs):
        """Mock Label that tracks visible attribute."""
        return MockComponent(*args, **kwargs)

    @staticmethod
    def Textbox(*args, **kwargs):
        """Mock Textbox that tracks visible attribute."""
        return MockComponent(*args, **kwargs)

    @staticmethod
    def Button(*args, **kwargs):
        """Mock Button that tracks interactive attribute."""
        button = MockComponent(*args, **kwargs)
        button.interactive = kwargs.get("interactive", True)
        return button

    @staticmethod
    def LoginButton(*args, **kwargs):
        """Mock LoginButton that tracks visible attribute."""
        return MockComponent(*args, **kwargs)

    @staticmethod
    def update(**kwargs):
        """Mock update() that returns a dict like real Gradio."""
        return kwargs

    Request = MagicMock
    Progress = MagicMock


# Mock for gradio.helpers with TrackedIterable
class GradioHelpersMock(MagicMock):
    """Mock for gradio.helpers module."""

    TrackedIterable = type("TrackedIterable", (), {"__init__": lambda self, *a: None})


# Mock heavy dependencies before any imports
# This is necessary to allow tests to run without full environment setup
sys.modules["mussel"] = MagicMock()
sys.modules["mussel.models"] = MagicMock()
sys.modules["mussel.utils"] = MagicMock()
sys.modules["mussel.utils.segment"] = MagicMock()
sys.modules["mussel.utils.feature_extract"] = MagicMock()
sys.modules["mussel.cli"] = MagicMock()
sys.modules["mussel.cli.tessellate"] = MagicMock()
sys.modules["gradio"] = GradioMock()
sys.modules["gradio.helpers"] = GradioHelpersMock()
sys.modules["huggingface_hub"] = MagicMock()
sys.modules["loguru"] = MagicMock()

# Import fixtures from test_fixtures.py to make them available to all tests
pytest_plugins = ["tests.test_fixtures"]


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _accept_fake_slides(request, monkeypatch):
    """UI tests use made-up slide files; skip the readable-WSI check for them.

    Tests that exercise the check itself opt out with
    ``@pytest.mark.real_slide_check``.
    """
    if request.node.get_closest_marker("real_slide_check"):
        return
    import mosaic.cli.validation as cli_validation

    # The CLI checks slides (path, type, readability) before loading models.
    monkeypatch.setattr(cli_validation, "slide_problem", lambda path, read=True: None)
    try:
        import mosaic.ui.pipeline as pipeline
    except Exception:  # pylint: disable=broad-except
        return
    monkeypatch.setattr(pipeline, "slide_read_error", lambda path: None)


@pytest.fixture(autouse=True)
def _reset_health_after_test():
    """A test that makes the pipeline fail marks the process unhealthy; without
    a reset every later analysis test fails with "unrecoverable GPU error"."""
    yield
    try:
        from mosaic import health
    except Exception:  # pylint: disable=broad-except
        return
    health._reset_for_tests()


@pytest.fixture(autouse=True)
def _no_unhealthy_telemetry(request, monkeypatch):
    """mark_unhealthy records a telemetry event and uploads it; tests that
    exercise the health checks must not write (or upload) real events.
    Tests of the recording itself opt out with ``@pytest.mark.real_telemetry``."""
    if request.node.get_closest_marker("real_telemetry"):
        return
    try:
        import mosaic.health as health
    except Exception:  # pylint: disable=broad-except
        return
    monkeypatch.setattr(health, "_record_in_telemetry", lambda reason: None)
