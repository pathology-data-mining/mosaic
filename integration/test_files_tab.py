"""My Files download/delete through the real Gradio app (local user mode)."""

from pathlib import Path

import pytest
from gradio_client import Client

from mosaic.ui.user_tabs import LOCAL_DEBUG_USERNAME
from mosaic.user_storage import delete_user_slide, get_slide_path, save_uploaded_slide


def _text(component):
    return str(
        component.get("value", component) if isinstance(component, dict) else component
    )


@pytest.fixture
def same_named_slides(tmp_path):
    """Two different uploads both called ``dup slide.svs``."""
    ids = []
    for content in (b"first copy", b"second copy"):
        src = tmp_path / content.decode().split()[0] / "dup slide.svs"
        src.parent.mkdir()
        src.write_bytes(content)
        ids.append(save_uploaded_slide(LOCAL_DEBUG_USERNAME, src)[0])
    yield ids
    for slide_id in ids:
        delete_user_slide(LOCAL_DEBUG_USERNAME, slide_id)


def test_table_lists_each_slide_by_its_own_id(gradio_server, same_named_slides):
    client = Client(gradio_server["url"], verbose=False)
    out = client.predict("", api_name="/load_files")
    table = out[1]
    rows = table.get("data", table) if isinstance(table, dict) else table
    listed = {row[0]: row[1] for row in rows}
    for slide_id in same_named_slides:
        assert listed[slide_id] == "dup slide.svs"


def test_download_gets_the_selected_copy_under_its_original_name(
    gradio_server, same_named_slides
):
    client = Client(gradio_server["url"], verbose=False)
    _, second = same_named_slides
    file_out, status = client.predict(second, "", api_name="/download_slide")
    assert "Download ready" in _text(status)
    path = Path(file_out["value"] if isinstance(file_out, dict) else file_out)
    assert path.name == "dup slide.svs"
    assert path.read_bytes() == b"second copy"


def test_delete_removes_only_the_selected_copy(gradio_server, same_named_slides):
    client = Client(gradio_server["url"], verbose=False)
    first, second = same_named_slides
    status = client.predict(second, "", api_name="/delete_slide")
    assert "Deleted" in _text(status)
    assert get_slide_path(LOCAL_DEBUG_USERNAME, second) is None
    assert get_slide_path(LOCAL_DEBUG_USERNAME, first).read_bytes() == b"first copy"
