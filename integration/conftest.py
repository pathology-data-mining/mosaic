"""Conftest for Gradio integration tests.

Unlike tests/conftest.py, this file does NOT mock gradio or loguru.
It mocks only the heavy ML/model dependencies so the real Gradio server
can start and accept HTTP connections.
"""

import socket
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

# Mock heavy ML deps (not installed in CI without GPU, or require large downloads).
# huggingface_hub is intentionally NOT mocked — gradio_client depends on it.
sys.modules["mussel"] = MagicMock()
sys.modules["mussel.models"] = MagicMock()
sys.modules["mussel.utils"] = MagicMock()
sys.modules["mussel.utils.segment"] = MagicMock()
sys.modules["mussel.utils.feature_extract"] = MagicMock()
sys.modules["mussel.cli"] = MagicMock()
sys.modules["mussel.cli.tessellate"] = MagicMock()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> bool:
    """Poll until the TCP port accepts connections or timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.2)
    return False


@pytest.fixture(scope="session")
def gradio_server():
    """Start the real Gradio app once for the whole integration test session.

    Yields a dict with ``url`` (str) and ``port`` (int).
    """
    port = _find_free_port()
    host = "127.0.0.1"

    mock_telemetry = MagicMock()

    with (
        patch(
            "mosaic.telemetry.TelemetryTracker.get_instance",
            return_value=mock_telemetry,
        ),
        patch("mosaic.ui.pipeline.start_background_model_download"),
    ):
        from mosaic.ui.app import launch_gradio
        from mosaic.ui.pipeline import set_cancer_subtype_maps

        # Populate cancer subtype maps in production format: display_name → code
        # (e.g. {"Lung Adenocarcinoma (LUAD)": "LUAD", "Unknown": "UNK"})
        sample_map = {
            "Lung Adenocarcinoma (LUAD)": "LUAD",
            "Bladder Urothelial Carcinoma (BLCA)": "BLCA",
            "Unknown": "UNK",
        }
        reversed_map = {v: k for k, v in sample_map.items()}
        cancer_subtypes = [v for v in sample_map.values() if v != "UNK"]
        set_cancer_subtype_maps(sample_map, reversed_map, cancer_subtypes)

        thread = threading.Thread(
            target=launch_gradio,
            kwargs={"server_name": host, "server_port": port, "share": False},
            daemon=True,
        )
        thread.start()

        assert _wait_for_port(
            host, port, timeout=20
        ), f"Gradio server did not come up on port {port} within 20 s"

    yield {"url": f"http://{host}:{port}", "port": port, "host": host}
    # Daemon thread exits automatically when the test process finishes.


@pytest.fixture(autouse=True)
def _reset_shared_runtime_state():
    """The server is shared by the whole session: start every test with a
    healthy app, an empty GPU queue and no registered runs."""
    from mosaic import health, run_control
    from mosaic.gpu_queue import gpu_queue

    def reset():
        health._reset_for_tests()
        with run_control._lock:
            run_control._by_session.clear()
        with gpu_queue._cond:
            gpu_queue._waiting.clear()
            gpu_queue._running.clear()
            gpu_queue._owners.clear()
            gpu_queue._cond.notify_all()

    reset()
    yield
    reset()
