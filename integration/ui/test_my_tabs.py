"""My Files and My Results (local mode: one fixed user, no sign-in)."""

import zipfile

from ui_support import write_settings_csv


def _rows(ui, header):
    table = ui.page.locator(f"table:has(th:has-text('{header}'))").last
    return [
        [c.strip() for c in r]
        for r in table.evaluate(
            "t => [...t.querySelectorAll('tbody tr')].map("
            "tr => [...tr.querySelectorAll('td')].map(td => td.innerText))"
        )
        if any(c.strip() for c in r)
    ]


def _open_tab(ui, name):
    ui.page.get_by_role("tab", name=name).click()
    ui.settle(500)
    # each tab has its own Refresh; the visible one belongs to this tab
    ui.page.locator("button:text-is('Refresh'):visible").first.click()
    ui.settle()


def _select_row(ui, header, row_text):
    table = ui.page.locator(f"table:has(th:has-text('{header}'))").last
    table.locator("tbody tr", has_text=row_text).first.locator("td").first.click()
    ui.settle(800)


def _download(ui, button):
    """Click a button that fills the tab's gr.File, then download that file.

    The File keeps showing the previous file until the new one arrives, so
    wait for its link to change."""
    link = ui.page.get_by_role("tabpanel").locator("a[download]")
    before = link.first.get_attribute("href") if link.count() else None
    ui.button(button).click()
    ui.page.wait_for_function(
        """([before]) => {
            const a = [...document.querySelectorAll('[role=tabpanel] a[download]')]
                .find(a => a.offsetParent !== null);
            return a && a.getAttribute('href') !== before;
        }""",
        arg=[before],
    )
    with ui.page.expect_download() as dl:
        link.first.click()
    return dl.value


def test_my_results_lists_a_finished_run_with_its_details_and_zip(ui):
    ui.upload(ui.fakes.slide("slideA.svs"))
    ui.select("Sex", "Female")
    ui.analyze()

    _open_tab(ui, "My Results")
    rows = _rows(ui, "Analysis ID")
    assert [r[1] for r in rows] == ["slideA.svs"]

    _select_row(ui, "Analysis ID", "slideA.svs")
    ui.button("View Details").click()
    ui.page.get_by_text("Analysis Settings").first.wait_for()
    assert "Pan-cancer (ATS)" in ui.page.locator("body").inner_text()

    zip_path = _download(ui, "Download ZIP").path()
    names = zipfile.ZipFile(zip_path).namelist()
    assert any(n.endswith("paladin_results.csv") for n in names)
    assert any(n.endswith("metadata.json") for n in names)


def test_a_grouped_sample_is_saved_as_one_result(ui, tmp_path):
    ui.upload(ui.fakes.slide("a.svs"), ui.fakes.slide("b.svs"))
    ui.upload_settings_csv(
        write_settings_csv(
            tmp_path,
            [
                ["a.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P1"],
                ["b.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P1"],
            ],
        )
    )
    ui.analyze()
    _open_tab(ui, "My Results")
    assert [r[1] for r in _rows(ui, "Analysis ID")] == ["P1 (2 slides)"]
    _select_row(ui, "Analysis ID", "P1 (2 slides)")
    ui.button("View Details").click()
    ui.page.get_by_text("a.svs, b.svs").first.wait_for()


def test_deleting_a_result_asks_first(ui):
    ui.upload(ui.fakes.slide("slideA.svs"))
    ui.select("Sex", "Female")
    ui.analyze()
    _open_tab(ui, "My Results")
    _select_row(ui, "Analysis ID", "slideA.svs")

    answers = iter([False, True])
    asked = []

    def on_dialog(dialog):
        asked.append(dialog.message)
        if next(answers):
            dialog.accept()
        else:
            dialog.dismiss()

    ui.page.on("dialog", on_dialog)
    ui.button("Delete Result").click()
    ui.wait_toast("cancelled")
    assert len(_rows(ui, "Analysis ID")) == 1

    ui.button("Delete Result").click()
    ui.wait_toast("Deleted")
    ui.settle()
    assert _rows(ui, "Analysis ID") == []
    assert len(asked) == 2 and "cannot be undone" in asked[0]


def test_same_named_uploads_are_downloaded_and_deleted_separately(ui):
    for content in (b"first copy", b"second copy"):
        ui.upload(ui.fakes.slide("dup.svs", content))
        ui.button("Clear").click()
        ui.settle()

    _open_tab(ui, "My Files")
    rows = _rows(ui, "Upload Date")
    assert [r[1] for r in rows] == ["dup.svs", "dup.svs"]
    ids = [r[0] for r in rows]

    contents = {}
    for slide_id in ids:
        _select_row(ui, "Upload Date", slide_id)
        assert ui.field("Selected Slide ID").input_value() == slide_id
        download = _download(ui, "Download Original")
        assert download.suggested_filename == "dup.svs"
        contents[slide_id] = open(download.path(), "rb").read()
    assert sorted(contents.values()) == [b"first copy", b"second copy"]

    ui.page.on("dialog", lambda d: d.accept())
    _select_row(ui, "Upload Date", ids[1])
    ui.button("Delete Slide").click()
    ui.wait_toast("Deleted")
    ui.settle()
    assert [r[0] for r in _rows(ui, "Upload Date")] == [ids[0]]
