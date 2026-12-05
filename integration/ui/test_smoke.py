"""The basic path: upload one slide, analyze, see results."""


def test_upload_and_analyze_one_slide(ui):
    ui.upload(ui.fakes.slide("slideA.svs"))
    ui.select("Sex", "Female")
    ui.analyze()
    rows = ui.paladin_rows()
    assert rows and {r[0] for r in rows} == {"slideA"}
    assert [c["slide"] for c in ui.fakes.analysis.calls] == ["slideA.svs"]
    assert ui.masks() == 1
    assert ui.page.get_by_role("button", name="Download Paladin Results").is_visible()
