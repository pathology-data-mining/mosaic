"""Fetching TCGA slides: examples, typed IDs, errors and the results cache."""

from ui_support import TCGA_UUIDS

LUAD = "TCGA-86-8074-01Z-00-DX1"
BLCA = "TCGA-G2-A2ES-01Z-00-DX1"
STAD = "TCGA-HU-A4GJ-01Z-00-DX1"


def test_example_click_fetches_and_prefills_settings(ui):
    ui.tcga_mode()
    ui.click_example(LUAD)

    assert ui.fakes.fetches == [LUAD]
    assert ui.settings() == {
        "Site Type": "Primary",
        "Sex": "Female",
        "Tissue Site": "Lung",
        "Cancer Subtype": "Lung Adenocarcinoma (LUAD)",
        "Segmentation Config": "TCGA",
    }
    ui.analyze()
    rows = ui.paladin_rows()
    assert rows and all(r[0].startswith(LUAD) for r in rows)


def test_another_example_replaces_the_slide_settings_and_results(ui):
    ui.tcga_mode()
    ui.click_example(LUAD)
    ui.analyze()
    assert ui.paladin_rows()

    ui.click_example(BLCA)
    assert ui.paladin_rows() == []  # the LUAD results are gone
    assert ui.settings()["Cancer Subtype"] == "Bladder Urothelial Carcinoma (BLCA)"
    assert ui.settings()["Sex"] == "Male"

    ui.analyze()
    assert all(r[0].startswith(BLCA) for r in ui.paladin_rows())
    assert ui.fakes.analysis.calls[-1]["slide"].startswith(BLCA)


def test_an_id_typed_without_fetching_is_not_analyzed(ui):
    ui.tcga_mode()
    ui.click_example(LUAD)
    ui.id_box().fill(STAD)
    ui.analyze()

    ui.wait_toast("is not the slide that was fetched")
    assert ui.fakes.analysis.calls == []


def test_a_repeated_analysis_comes_from_the_results_cache(ui):
    """The cache key must match between saving and looking up results."""
    ui.tcga_mode()
    ui.click_example(LUAD)
    ui.analyze()
    first = ui.paladin_rows()
    ui.analyze()

    assert len(ui.fakes.analysis.calls) == 1
    assert ui.paladin_rows() == first


def test_changed_settings_are_not_served_from_the_cache(ui):
    ui.tcga_mode()
    ui.click_example(LUAD)
    ui.analyze()
    ui.select("Tissue Site", "Unknown")
    ui.analyze()

    assert len(ui.fakes.analysis.calls) == 2


def test_fetch_by_uuid_shows_the_barcode(ui):
    ui.tcga_mode()
    ui.fetch(TCGA_UUIDS[STAD])
    ui.wait_fetched(STAD)
    assert ui.id_box().input_value() == STAD


def test_unknown_and_malformed_ids_explain_the_problem(ui):
    ui.tcga_mode()
    ui.fetch("TCGA-XX-0000-01Z-00-DX1")
    ui.wait_toast("No slide found")
    ui.fetch("not-an-id")
    ui.wait_toast("Invalid slide ID format")
    ui.button("Fetch Slide").wait_for()
    ui.id_box().fill("")
    ui.button("Fetch Slide").click()
    ui.wait_toast("Please enter a TCGA slide ID")
    assert ui.fakes.fetches == []


def test_the_last_example_clicked_wins_while_a_fetch_is_running(ui):
    """A second example clicked during a fetch used to be silently dropped,
    leaving the first slide fetched and analyzed."""
    ui.tcga_mode()
    with ui.fakes.hold_fetches():
        ui.page.get_by_role("button", name=LUAD).first.click()
        ui.fakes.wait_for_fetch(LUAD)
        ui.page.get_by_role("button", name=BLCA).first.click()
        ui.settle(1_000)
    ui.wait_fetched(BLCA)
    ui.settle(1_500)

    assert ui.fakes.fetches[-1] == BLCA
    assert ui.id_box().input_value() == BLCA
    assert ui.settings()["Cancer Subtype"] == "Bladder Urothelial Carcinoma (BLCA)"
    ui.analyze()
    assert all(r[0].startswith(BLCA) for r in ui.paladin_rows())


def test_analyze_waits_for_the_last_clicked_example_to_arrive(ui):
    """With a second example still fetching, Analyze must not run the first
    slide (which later fetch results would then overwrite mid-run)."""
    ui.tcga_mode()
    with ui.fakes.hold_fetches(LUAD, BLCA) as release:
        ui.page.get_by_role("button", name=LUAD).first.click()
        ui.fakes.wait_for_fetch(LUAD)
        ui.page.get_by_role("button", name=BLCA).first.click()
        ui.settle(500)
        release(LUAD)  # the first fetch lands; the BLCA one is still running
        ui.wait_fetched(LUAD)
        ui.fakes.wait_for_fetch(BLCA)

        assert ui.id_box().input_value() == BLCA  # the box shows the last click
        ui.analyze()
        ui.wait_toast("is not the slide that was fetched")
        assert ui.fakes.analysis.calls == []
    ui.wait_fetched(BLCA)
    ui.analyze()
    assert [c["slide"].split(".")[0] for c in ui.fakes.analysis.calls] == [BLCA]


def test_a_fetch_landing_after_switching_to_upload_does_not_take_over(ui):
    """Start a fetch, switch to Upload and upload a slide before it lands:
    the uploaded slide must keep its own settings, not the TCGA slide's."""
    ui.tcga_mode()
    with ui.fakes.hold_fetches(LUAD) as release:
        ui.fetch(LUAD)
        ui.fakes.wait_for_fetch(LUAD)
        ui.upload_mode()
        ui.upload(ui.fakes.slide("slideA.svs"))
        ui.select("Sex", "Male")
        mine = ui.settings()
        release(LUAD)
        ui.settle(3_000)
    assert ui.settings() == mine
    ui.analyze()
    (call,) = ui.fakes.analysis.calls
    assert call["slide"] == "slideA.svs"
    assert call["sex"] == "Male" and call["cancer_subtype"] == "Unknown"


def test_a_fetch_landing_after_clear_does_not_refill_the_form(ui):
    from ui_support import DEFAULT_SETTINGS

    ui.tcga_mode()
    with ui.fakes.hold_fetches(LUAD) as release:
        ui.fetch(LUAD)
        ui.fakes.wait_for_fetch(LUAD)
        ui.button("Clear").click()
        ui.settle(1_000)
        release(LUAD)
        ui.settle(3_000)
    assert ui.settings() == DEFAULT_SETTINGS


def test_enter_in_the_id_box_fetches(ui):
    ui.tcga_mode()
    ui.id_box().fill(LUAD)
    ui.id_box().press("Enter")
    ui.wait_fetched(LUAD)
    assert ui.fakes.fetches == [LUAD]


def test_enter_after_a_slow_button_fetch_gets_the_last_slide(ui):
    """The button and Enter are one event: the later request wins even when
    the earlier fetch is the slow one."""
    ui.tcga_mode()
    with ui.fakes.hold_fetches(LUAD) as release:
        ui.fetch(LUAD)
        ui.fakes.wait_for_fetch(LUAD)
        ui.id_box().fill(BLCA)
        ui.id_box().press("Enter")
        ui.settle(1_000)
        release(LUAD)
        ui.wait_fetched(BLCA)
        ui.settle(2_000)
    assert ui.id_box().input_value() == BLCA
    assert ui.settings()["Cancer Subtype"] == "Bladder Urothelial Carcinoma (BLCA)"


def test_a_gdc_outage_says_so_and_the_space_check_reports_it(ui):
    """2026-12-19: GDC reset the Space's downloads; the scheduled check
    waited 10 min for a status that never came and called it unclassified."""
    import sys
    from argparse import Namespace
    from pathlib import Path

    import pytest

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import hf_space_e2e  # pylint: disable=import-outside-toplevel

    ui.fakes.gdc_down = True
    ui.tcga_mode()
    ui.fetch(LUAD)
    ui.wait_toast("Could not download the slide from the GDC")

    args = Namespace(url=ui.url, tcga_barcode=LUAD)
    with pytest.raises(hf_space_e2e.StageFailure) as failure:
        hf_space_e2e.stage_tcga_fetch(ui.page, args)
    assert failure.value.category == "external_gdc"
    assert "try again in a few minutes" in str(failure.value)
