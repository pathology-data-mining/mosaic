"""Slides whose subtype has no Paladin models are explained, not left blank."""

import pandas as pd
from PIL import Image

import mosaic.ui.pipeline as pipeline


def _results_for(subtype_by_slide):
    """analyze_slide stand-in: Aeon predicts the mapped subtype; only LUAD
    has biomarker models."""

    def analyze(slide_path, progress=None, **_):
        name = str(getattr(slide_path, "name", slide_path)).rsplit("/", 1)[-1]
        code = subtype_by_slide[name]
        aeon = pd.DataFrame(
            {"Confidence": [0.8, 0.2]},
            index=pd.Index([code, "BLCA"], name="Cancer Subtype"),
        )
        rows = [[code, "EGFR", 0.81, "Pan-cancer (ATS)"]] if code == "LUAD" else []
        paladin = pd.DataFrame(
            rows, columns=["Cancer Subtype", "Biomarker", "Prob. Present", "Weights"]
        )
        return Image.new("RGB", (64, 48)), aeon, paladin

    return analyze


def _paladin_note(ui):
    text = ui.page.locator("body").inner_text()
    return text[text.find("No biomarker predictions") :][:400]


def test_a_subtype_without_models_is_explained(ui, monkeypatch):
    monkeypatch.setattr(pipeline, "analyze_slide", _results_for({"slideA.svs": "ACC"}))
    ui.upload(ui.fakes.slide("slideA.svs"))
    ui.select("Sex", "Female")
    ui.analyze()

    note = _paladin_note(ui)
    assert "No biomarker predictions for slideA" in note
    assert "(ACC)" in note and "Aeon's top prediction" in note
    assert ui.paladin_rows() == []


def test_only_the_slide_without_models_is_explained_in_a_batch(ui, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "analyze_slide",
        _results_for({"slideA.svs": "ACC", "slideB.svs": "LUAD"}),
    )
    ui.upload(ui.fakes.slide("slideA.svs"), ui.fakes.slide("slideB.svs"))
    ui.select("Sex", "Female")
    ui.analyze()

    assert {r[0] for r in ui.paladin_rows()} == {"slideB"}
    note = _paladin_note(ui)
    assert "No biomarker predictions for slideA" in note
    assert "slideB" not in note
