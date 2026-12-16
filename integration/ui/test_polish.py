"""Small UI polish: tabs load when opened, help text, long names."""


def _storage_text(ui):
    """The My Files tab's storage line (the analysis page has its own)."""
    line = ui.page.get_by_role("tabpanel").locator("p", has_text="Storage:")
    line.first.wait_for()
    return line.first.inner_text()


def test_my_files_and_results_load_without_refresh(ui):
    """They showed "Storage: Loading..." until Refresh, then went stale."""
    assert "Loading" not in _storage_text(ui)

    ui.upload(ui.fakes.slide("slideA.svs"))
    ui.select("Sex", "Female")
    ui.analyze()

    ui.page.get_by_role("tab", name="My Results").click()
    ui.page.locator(
        "table:has(th:has-text('Analysis ID')) tbody tr", has_text="slideA.svs"
    ).first.wait_for()
    ui.page.get_by_role("tab", name="My Files").click()
    ui.page.locator(
        "table:has(th:has-text('Upload Date')) tbody tr", has_text="slideA.svs"
    ).first.wait_for()
    assert "1 files" in _storage_text(ui)


LONG = (
    "TCGA-like_very_long_slide_name_from_a_scanner_export_2026-12-07_"
    "patient-000123_block-A1_section-04_HE_40x.svs"
)
_TABLE_LAYOUT = """() => {
  const b = document.getElementById('settings-table');
  const tables = [...b.querySelectorAll('table')];
  const t = tables.reduce((a, x) => x.querySelectorAll('tbody tr').length >
      (a ? a.querySelectorAll('tbody tr').length : -1) ? x : a, null);
  const box = b.getBoundingClientRect();
  return {
    right: box.right,
    headers: [...t.querySelectorAll('thead th')].map(
        th => [th.innerText.trim().replace(/\\s+/g, ' '), th.getBoundingClientRect().right]),
    rows: [...t.querySelectorAll('tbody tr')].map(r => r.getBoundingClientRect().height),
    page: document.documentElement.scrollWidth,
  };
}"""


def test_settings_table_keeps_long_names_short_and_every_column_in_view(ui):
    """A long file name wrapped one letter per line (a ~500 px row) in a
    squeezed Slide column, and Sample ID sat beyond the table's edge."""
    ui.upload(ui.fakes.slide(LONG), ui.fakes.slide("slideA.svs"))
    for width in (1500, 1400):
        ui.page.set_viewport_size({"width": width, "height": 1000})
        ui.settle(800)
        layout = ui.page.evaluate(_TABLE_LAYOUT)
        assert layout["headers"][-1][0] == "Sample ID"
        assert all(right <= layout["right"] + 1 for _, right in layout["headers"])
        assert max(layout["rows"]) < 120  # two clamped lines, not one letter each

    ui.page.set_viewport_size({"width": 390, "height": 844})
    ui.settle(800)
    assert ui.page.evaluate(_TABLE_LAYOUT)["page"] <= 390


def test_help_explains_samples_and_the_settings_csv(ui):
    ui.page.get_by_text("Documentation & Help").first.click()
    ui.settle(800)
    help_text = ui.page.locator("body").inner_text()
    assert "Per-Slide Settings and Samples" in help_text
    assert "combined into one sample" in help_text
    assert (
        "Slide,Site Type,Sex,Tissue Site,Cancer Subtype,Segmentation Config,Sample ID"
        in help_text
    )
    # stale claims that no longer match the app
    assert "Results appear progressively as each slide completes" not in help_text
    assert "Must be provided; empty = prompted at analysis" not in help_text
    # H-optimus-0 is an image-only pathology model, not a vision-language one
    assert "Vision-language" not in help_text
    assert "Pathology foundation model" in help_text


def test_the_terms_of_use_are_visible_without_opening_anything(ui):
    """The terms govern every upload; they were only in the collapsed help."""
    from mosaic.ui.app import TERMS_URL

    notice = ui.page.locator("#terms-notice")
    assert notice.is_visible()
    text = notice.inner_text()
    assert "Research use only" in text and "non-commercial" in text
    assert "protected health information" in text
    link = notice.locator(f"a[href='{TERMS_URL}']")
    assert link.count() == 1 and link.get_attribute("target") == "_blank"
    # Every link to the terms opens a new tab: a same-frame link would leave
    # the app, losing the session and cancelling a running analysis.
    ui.page.get_by_text("Documentation & Help").first.click()
    ui.settle(800)
    links = ui.page.locator("a[href$='terms']")
    assert links.count() >= 2
    for i in range(links.count()):
        assert links.nth(i).get_attribute("target") == "_blank", links.nth(
            i
        ).get_attribute("href")

    ui.page.set_viewport_size({"width": 390, "height": 844})
    ui.settle(500)
    assert notice.is_visible()


def test_the_terms_page_is_readable(ui):
    """The notice links to /terms, a page rendered from LICENSE, not HF's
    unwrapped raw-file view."""
    page = ui.page.context.new_page()
    response = page.goto(f"{ui.url}/terms")
    assert response.status == 200
    assert page.locator("h1").inner_text().strip().endswith("Terms of Use")
    assert page.locator("p").count() > 10
    # paragraphs wrap: nothing wider than the window
    assert (
        page.evaluate("document.documentElement.scrollWidth")
        <= page.viewport_size["width"]
    )
    page.close()
