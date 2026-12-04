"""My Results details and ZIP through the real Gradio app (local user mode)."""

import uuid

import pandas as pd
import pytest
from gradio_client import Client
from PIL import Image

from mosaic.ui.user_tabs import LOCAL_DEBUG_USERNAME
from mosaic.user_results import delete_analysis_results, save_analysis_results


@pytest.fixture
def saved_result():
    analysis_id = f"{uuid.uuid4()}_0"
    save_analysis_results(
        username=LOCAL_DEBUG_USERNAME,
        analysis_id=analysis_id,
        slide_id="",
        slide_name="TCGA-XX-0000-01Z-00-DX1.svs",
        settings={
            "seg_config": "TCGA",
            "site_type": "Primary",
            "sex": "Female",
            "tissue_site": "Lung",
            "cancer_subtype": "LUAD",  # provided -> Aeon not run
            "paladin_weights": "ats",
        },
        # what the pipeline saves when Aeon is skipped: the given subtype at 1.0
        aeon_results=pd.DataFrame({"Confidence": [1.0]}, index=pd.Index(["LUAD"])),
        paladin_results=pd.DataFrame(
            {
                "Cancer Subtype": ["LUAD"],
                "Biomarker": ["EGFR"],
                "Prob. Present": [0.0083971275016665],
                "Weights": ["Pan-cancer (ATS)"],
            }
        ),
        slide_mask=Image.new("RGB", (32, 32)),
    )
    yield analysis_id
    delete_analysis_results(LOCAL_DEBUG_USERNAME, analysis_id)


def test_details_and_zip(gradio_server, saved_result):
    client = Client(gradio_server["url"], verbose=False)
    out = client.predict(saved_result, "", api_name="/view_result_details")
    # the Accordion is a layout block, not an API output
    metadata_md, _mask, aeon, paladin, _status = out[-5:]
    text = metadata_md if isinstance(metadata_md, str) else str(metadata_md)
    assert "provided; Aeon not run" in text
    assert "Pan-cancer (ATS)" in text and "paladin_weights**: ats" not in text
    # the made-up "prediction" at confidence 1 is not shown
    assert not (isinstance(aeon, dict) and aeon.get("visible") and aeon.get("value"))
    value = paladin.get("value", paladin) if isinstance(paladin, dict) else paladin
    probs = [row[2] for row in value["data"]]
    assert probs == [0.008]

    zip_file, status = client.predict(saved_result, "", api_name="/download_result_zip")
    status_text = status.get("value", status) if isinstance(status, dict) else status
    assert "click the file below" in str(status_text)
    assert zip_file


def test_cancelled_delete_keeps_the_result(gradio_server, saved_result):
    """The Delete button confirms in the browser; cancelling sends a sentinel."""
    from mosaic.ui.user_tabs import DELETE_CANCELLED
    from mosaic.user_results import load_analysis_results

    client = Client(gradio_server["url"], verbose=False)
    status = client.predict(DELETE_CANCELLED, "", api_name="/delete_result")
    text = status.get("value", status) if isinstance(status, dict) else status
    assert "cancelled" in str(text).lower()
    assert load_analysis_results(LOCAL_DEBUG_USERNAME, saved_result) is not None


def test_settings_csv_upload_warns_about_corrected_values(gradio_server, tmp_path):
    """Invalid CSV values used to be corrected without any message."""
    import csv
    from unittest.mock import patch

    from gradio_client import handle_file

    path = tmp_path / "settings.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(
            [
                [
                    "Slide",
                    "Site Type",
                    "Sex",
                    "Tissue Site",
                    "Cancer Subtype",
                    "Segmentation Config",
                ],
                ["a.svs", "Primay", "F", "Unknown", "Not A Subtype", "Biopsy"],
            ]
        )
    client = Client(gradio_server["url"], verbose=False)
    with patch("gradio.Warning") as warn:
        out = client.predict(handle_file(str(path)), api_name="/read_settings")
    messages = " ".join(str(c.args[0]) for c in warn.call_args_list)
    assert "'Not A Subtype'" in messages and "Aeon will predict it" in messages
    assert "'Primay'" in messages and "'F'" in messages
    value = out.get("value", out) if isinstance(out, dict) else out
    row = value["data"][0]
    assert row[1] == "Primary" and row[2] == "" and row[4] == "Unknown"


def test_cancelled_delete_is_announced(gradio_server, saved_result):
    """The status box is hidden by the refresh after a delete, so the
    outcome must also be shown as a toast."""
    from unittest.mock import patch

    from mosaic.ui.user_tabs import DELETE_CANCELLED

    client = Client(gradio_server["url"], verbose=False)
    with patch("gradio.Info") as info:
        client.predict(DELETE_CANCELLED, "", api_name="/delete_result")
    assert any("cancelled" in str(c.args[0]).lower() for c in info.call_args_list)


def test_grouped_sample_details_list_its_slides(gradio_server):
    analysis_id = f"{uuid.uuid4()}_0"
    save_analysis_results(
        username=LOCAL_DEBUG_USERNAME,
        analysis_id=analysis_id,
        slide_id="",
        slide_name="P1 (2 slides)",
        settings={
            "seg_config": "Biopsy",
            "site_type": "Primary",
            "sex": "Male",
            "tissue_site": "Lung",
            "cancer_subtype": "Unknown",
            "paladin_weights": "ats",
            "sample_id": "P1",
            "slides": ["a.svs", "b.svs"],
        },
        aeon_results=pd.DataFrame({"Confidence": [0.9]}, index=pd.Index(["LUAD"])),
        paladin_results=pd.DataFrame(
            {"Cancer Subtype": ["LUAD"], "Biomarker": ["EGFR"], "Prob. Present": [0.5]}
        ),
        slide_mask=Image.new("RGB", (32, 32)),
    )
    try:
        client = Client(gradio_server["url"], verbose=False)
        out = client.predict(analysis_id, "", api_name="/view_result_details")
        text = str(out[-5])
        assert "**slides**: a.svs, b.svs" in text
        assert "**sample_id**: P1" in text
    finally:
        delete_analysis_results(LOCAL_DEBUG_USERNAME, analysis_id)
