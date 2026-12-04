"""Result-panel notes and Paladin table display (UX follow-ups)."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from PIL import Image

from mosaic.ui.app import analyze_slides, set_cancer_subtype_maps

# Positions in analyze_slides' yielded tuple (see app.py analyze_button outputs)
AEON_TABLE, AEON_NOTE, PALADIN_TABLE, PALADIN_NOTE, PALADIN_DL = 2, 3, 5, 6, 7


def _settings(subtype="Unknown"):
    return pd.DataFrame(
        {
            "Slide": ["test_slide_1.svs"],
            "Site Type": ["Primary"],
            "Sex": ["Female"],
            "Tissue Site": ["Unknown"],
            "Cancer Subtype": [subtype],
            "Segmentation Config": ["Biopsy"],
        }
    )


def _final(results, subtype, files, out_dir):
    with patch("mosaic.ui.pipeline.analyze_slide", return_value=results):
        with patch("mosaic.ui.app.create_user_directory", return_value=out_dir):
            gen = analyze_slides(
                files,
                _settings(subtype),
                "Primary",
                "Female",
                "Unknown",
                subtype,
                "",
                "Biopsy",
                out_dir,
            )
            return list(gen)[-1]


def _paladin(rows):
    return pd.DataFrame(
        rows, columns=["Cancer Subtype", "Biomarker", "Prob. Present", "Weights"]
    )


@pytest.fixture
def maps(mock_cancer_subtype_maps):
    set_cancer_subtype_maps(*mock_cancer_subtype_maps)
    return mock_cancer_subtype_maps


def test_msi_high_note_explains_missing_mss_biomarkers(
    maps, sample_files_single, temp_output_dir
):
    paladin = _paladin([["COAD", "MSI_TYPE", 0.71, "Pan-cancer (ATS)"]])
    aeon = pd.DataFrame({"Cancer Subtype": ["COAD"], "Confidence": [0.9]})
    final = _final(
        (Image.new("RGB", (10, 10)), aeon, paladin),
        "Unknown",
        sample_files_single,
        temp_output_dir,
    )
    note = final[PALADIN_NOTE]["value"]
    assert "MSI-high" in note and "0.71" in note


def test_no_msi_note_when_msi_low(maps, sample_files_single, temp_output_dir):
    paladin = _paladin(
        [
            ["COAD", "MSI_TYPE", 0.2, "Pan-cancer (ATS)"],
            ["COAD", "KRAS_ONCOGENIC", 0.6, "Pan-cancer (ATS)"],
        ]
    )
    aeon = pd.DataFrame({"Cancer Subtype": ["COAD"], "Confidence": [0.9]})
    final = _final(
        (Image.new("RGB", (10, 10)), aeon, paladin),
        "Unknown",
        sample_files_single,
        temp_output_dir,
    )
    assert "MSI-high" not in final[PALADIN_NOTE].get("value", "")


def test_aeon_skipped_note_when_subtype_given(
    maps, sample_files_single, temp_output_dir
):
    subtype_name = next(k for k in maps[0] if k != "Unknown")
    paladin = _paladin([["LUAD", "EGFR", 0.3, "Pan-cancer (ATS)"]])
    aeon = pd.DataFrame({"Cancer Subtype": ["LUAD"], "Confidence": [1.0]})
    final = _final(
        (Image.new("RGB", (10, 10)), aeon, paladin),
        subtype_name,
        sample_files_single,
        temp_output_dir,
    )
    assert final[AEON_TABLE]["visible"] is False
    assert final[AEON_NOTE]["visible"] is True
    assert "Aeon not run" in final[AEON_NOTE]["value"]


def test_paladin_table_shows_code_but_csv_keeps_full_name(
    maps, sample_files_single, temp_output_dir
):
    paladin = _paladin([["LUAD", "EGFR", 0.3, "Pan-cancer (ATS)"]])
    aeon = pd.DataFrame({"Cancer Subtype": ["LUAD"], "Confidence": [0.9]})
    final = _final(
        (Image.new("RGB", (10, 10)), aeon, paladin),
        "Unknown",
        sample_files_single,
        temp_output_dir,
    )
    table = final[PALADIN_TABLE]
    df = table["value"] if isinstance(table, dict) else table
    assert list(df["Cancer Subtype"]) == ["LUAD"]
    csv_path = final[PALADIN_DL].value
    csv_df = pd.read_csv(csv_path["path"] if isinstance(csv_path, dict) else csv_path)
    assert "(LUAD)" in csv_df["Cancer Subtype"][0]


def test_failed_biomarkers_hidden_from_table_but_reported(
    maps, sample_files_single, temp_output_dir
):
    paladin = _paladin(
        [
            ["LUAD", "EGFR", 0.3, "Pan-cancer (ATS)"],
            ["LUAD", "KRAS", float("nan"), "Pan-cancer (ATS)"],
        ]
    )
    aeon = pd.DataFrame({"Cancer Subtype": ["LUAD"], "Confidence": [0.9]})
    final = _final(
        (Image.new("RGB", (10, 10)), aeon, paladin),
        "Unknown",
        sample_files_single,
        temp_output_dir,
    )
    table = final[PALADIN_TABLE]
    df = table["value"] if isinstance(table, dict) else table
    assert list(df["Biomarker"]) == ["EGFR"]
    note = final[PALADIN_NOTE]["value"]
    assert "failed to run" in note and "KRAS" in note
    csv_path = final[PALADIN_DL].value
    csv_df = pd.read_csv(csv_path["path"] if isinstance(csv_path, dict) else csv_path)
    assert set(csv_df["Biomarker"]) == {"EGFR", "KRAS"}


@pytest.mark.real_slide_check
def test_unreadable_slide_rejected_with_clear_error(
    maps, sample_files_single, temp_output_dir, tmp_path
):
    import gradio as gr

    fake = tmp_path / "test_slide_1.svs"
    fake.write_text("not a slide")
    sample_files_single[0].name = str(fake)
    with patch(
        "mosaic.ui.pipeline.slide_read_error",
        return_value="test_slide_1.svs is not a readable whole-slide image (x)",
    ):
        with pytest.raises(gr.Error, match="not a readable whole-slide image"):
            _final((None, None, None), "Unknown", sample_files_single, temp_output_dir)


@pytest.mark.real_slide_check
@pytest.mark.parametrize("as_path", [True, False])
def test_slide_check_uses_full_path_for_path_inputs(
    maps, temp_output_dir, tmp_path, as_path
):
    """TCGA slides arrive as Path objects; Path.name is only the filename."""
    import gradio as gr

    slide = tmp_path / "cache" / "uuid" / "test_slide_1.svs"
    slide.parent.mkdir(parents=True)
    slide.write_text("x")
    seen = []

    def record(path):
        seen.append(str(path))
        return "stop here"

    with patch("mosaic.ui.pipeline.slide_read_error", side_effect=record):
        with pytest.raises(gr.Error, match="stop here"):
            _final(
                (None, None, None),
                "Unknown",
                [slide if as_path else str(slide)],
                temp_output_dir,
            )
    assert seen == [str(slide)]


def test_results_written_even_if_session_dir_was_reaped(
    maps, sample_files_single, temp_output_dir
):
    """A tab idle past the session TTL has its folder reaped; Analyze still works."""
    import shutil

    paladin = _paladin([["LUAD", "EGFR", 0.3, "Pan-cancer (ATS)"]])
    aeon = pd.DataFrame({"Cancer Subtype": ["LUAD"], "Confidence": [0.9]})
    session_dir = Path(temp_output_dir) / "reaped_session"
    session_dir.mkdir()
    shutil.rmtree(session_dir)
    final = _final(
        (Image.new("RGB", (10, 10)), aeon, paladin),
        "Unknown",
        sample_files_single,
        session_dir,
    )
    csv_path = final[PALADIN_DL].value
    assert Path(csv_path["path"] if isinstance(csv_path, dict) else csv_path).exists()


def test_msi_failure_note_explains_missing_mss_biomarkers(
    maps, sample_files_single, temp_output_dir
):
    paladin = _paladin([["COAD", "MSI_TYPE", float("nan"), "Pan-cancer (ATS)"]])
    aeon = pd.DataFrame({"Cancer Subtype": ["COAD"], "Confidence": [0.9]})
    final = _final(
        (Image.new("RGB", (10, 10)), aeon, paladin),
        "Unknown",
        sample_files_single,
        temp_output_dir,
    )
    note = final[PALADIN_NOTE]["value"]
    assert "MSI status unknown" in note and "not run" in note


def test_settings_rows_are_matched_to_slides_by_name():
    """A settings CSV in another order, or naming a slide that wasn't
    uploaded, must not apply one slide's settings to another."""
    import gradio as gr

    from mosaic.ui.pipeline import align_settings_to_slides

    settings = pd.DataFrame(
        {"Slide": ["b.svs", "a.svs"], "Cancer Subtype": ["LUAD", "COAD"]}
    )
    aligned = align_settings_to_slides(settings, ["a.svs", "b.svs"])
    assert list(aligned["Slide"]) == ["a.svs", "b.svs"]
    assert list(aligned["Cancer Subtype"]) == ["COAD", "LUAD"]

    wrong = pd.DataFrame(
        {"Slide": ["a.svs", "wrong.svs"], "Cancer Subtype": ["COAD", "LUAD"]}
    )
    with pytest.raises(gr.Error, match="no settings row for b.svs"):
        align_settings_to_slides(wrong, ["a.svs", "b.svs"])
    dup = pd.DataFrame(
        {"Slide": ["a.svs", "a.svs"], "Cancer Subtype": ["COAD", "LUAD"]}
    )
    with pytest.raises(gr.Error, match="no settings row for b.svs"):
        align_settings_to_slides(dup, ["a.svs", "b.svs"])
    # two uploads that share a file name pair in upload order (not an error)
    same = align_settings_to_slides(dup, ["a.svs", "a.svs"])
    assert list(same["Cancer Subtype"]) == ["COAD", "LUAD"]
    with pytest.raises(gr.Error, match="too many rows for a.svs"):
        align_settings_to_slides(
            pd.DataFrame(
                {"Slide": ["a.svs", "a.svs", "b.svs"], "Cancer Subtype": ["X"] * 3}
            ),
            ["a.svs", "b.svs", "c.svs"],
        )
    # one slide: settings come from the dropdowns, names not checked
    assert align_settings_to_slides(wrong.iloc[:1], ["x.svs"]) is not None
