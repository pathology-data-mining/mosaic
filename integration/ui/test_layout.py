"""Phone-width layout."""

import pytest


@pytest.fixture
def phone(ui):
    ui.page.set_viewport_size({"width": 390, "height": 844})
    ui.settle(500)
    return ui


def test_phone_width_has_no_sideways_page_scroll_and_reachable_results(phone):
    ui = phone
    ui.tcga_mode()
    ui.click_example("TCGA-86-8074-01Z-00-DX1")
    ui.analyze()

    width = ui.page.evaluate("document.documentElement.scrollWidth")
    assert width <= 390
    table = ui.page.locator("#paladin-results-table")
    table.scroll_into_view_if_needed()
    assert table.is_visible()
    assert ui.paladin_rows()
