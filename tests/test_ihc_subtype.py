"""The IHC subtype is accepted but no model uses it; say so."""

import pytest

from mosaic import analysis


def _run(ihc_subtype, mocker):
    mocker.patch.object(analysis, "extract_user_info")
    logger = mocker.patch.object(analysis, "logger")
    # an unknown segmentation config stops the run right after the checks
    with pytest.raises(ValueError, match="segmentation configuration"):
        analysis.analyze_slide(
            slide_path="slide.svs",
            seg_config="not-a-config",
            site_type="Primary",
            sex="Female",
            tissue_site="Breast",
            cancer_subtype="BRCA",
            cancer_subtype_name_map={},
            ihc_subtype=ihc_subtype,
        )
    messages = [str(c.args[0]) for c in logger.warning.call_args_list]
    return [m for m in messages if "IHC subtype" in m]


def test_a_given_ihc_subtype_is_reported_as_unused(mocker):
    (warning,) = _run("HR+/HER2-", mocker)
    assert "currently has no effect" in warning


def test_no_warning_without_an_ihc_subtype(mocker):
    assert _run("", mocker) == []
