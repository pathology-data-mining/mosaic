"""The note for samples whose cancer subtype has no Paladin models."""

import pandas as pd

from mosaic.ui import pipeline


def _aeon(code):
    return pd.DataFrame(
        {"Confidence": [0.9, 0.1]},
        index=pd.Index([code, "LUAD"], name="Cancer Subtype"),
    )


def test_names_the_subtype_and_where_it_came_from(mocker):
    mocker.patch.object(
        pipeline, "get_oncotree_code_name", lambda c: "Adrenocortical Carcinoma"
    )
    note = pipeline._no_biomarker_note("s1", _aeon("ACC"), pd.DataFrame(), False)
    assert "s1" in note and "Adrenocortical Carcinoma (ACC)" in note
    assert "Aeon's top prediction" in note
    given = pipeline._no_biomarker_note("s1", _aeon("ACC"), None, True)
    assert "the cancer subtype given" in given


def test_no_note_with_biomarker_rows_or_without_any_result():
    rows = pd.DataFrame({"Biomarker": ["EGFR"]})
    assert pipeline._no_biomarker_note("s1", _aeon("LUAD"), rows, False) is None
    assert pipeline._no_biomarker_note("s1", None, None, False) is None
