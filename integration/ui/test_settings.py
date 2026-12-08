"""Settings follow the slide they belong to; tables and CSVs per slide."""

from ui_support import DEFAULT_SETTINGS as DEFAULTS
from ui_support import write_settings_csv

LUAD = "TCGA-86-8074-01Z-00-DX1"


def test_settings_chosen_before_uploading_are_kept(ui):
    ui.select("Sex", "Female")
    ui.select("Tissue Site", "Lung")
    ui.upload(ui.fakes.slide("slideA.svs"))
    assert ui.settings()["Sex"] == "Female"
    assert ui.settings()["Tissue Site"] == "Lung"
    ui.analyze()
    assert ui.fakes.analysis.calls[0]["sex"] == "Female"
    assert ui.fakes.analysis.calls[0]["tissue_site"] == "Lung"


def test_switching_from_a_tcga_slide_to_upload_resets_settings_and_results(ui):
    ui.tcga_mode()
    ui.click_example(LUAD)
    ui.analyze()
    ui.upload_mode()
    assert ui.settings() == DEFAULTS
    assert ui.paladin_rows() == []

    # an uploaded slide never inherits the TCGA slide's pre-filled settings
    ui.upload(ui.fakes.slide("slideA.svs"))
    assert ui.settings() == DEFAULTS


def test_clear_resets_slides_settings_and_results(ui):
    ui.upload(ui.fakes.slide("slideA.svs"))
    ui.select("Sex", "Female")
    ui.analyze()
    assert ui.paladin_rows()
    ui.button("Clear").click()
    ui.settle()
    assert ui.settings() == DEFAULTS
    assert ui.paladin_rows() == []
    assert ui.masks() == 0


def test_several_slides_get_a_settings_table_with_their_own_sample_ids(ui):
    # two different slides that share a file name
    ui.upload(
        ui.fakes.slide("slide.svs", b"one"),
        ui.fakes.slide("slide.svs", b"two"),
        ui.fakes.slide("other.svs"),
    )
    rows = ui.table("settings-table")
    assert [r[0] for r in rows] == ["slide.svs", "slide.svs", "other.svs"]
    assert [r[-1] for r in rows] == ["slide", "slide_2", "other"]


def test_a_settings_csv_groups_slides_into_samples(ui, tmp_path):
    ui.upload(ui.fakes.slide("a.svs"), ui.fakes.slide("b.svs"), ui.fakes.slide("c.svs"))
    ui.upload_settings_csv(
        write_settings_csv(
            tmp_path,
            [
                ["a.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P1"],
                ["b.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P1"],
                ["c.svs", "Primary", "Male", "Lung", "LUAD", "Biopsy", "P2"],
            ],
        )
    )
    ui.analyze()

    assert ui.fakes.aggregated == [("P1", 2)]
    assert [c["slide"] for c in ui.fakes.analysis.calls] == ["c.svs"]
    assert {r[0] for r in ui.paladin_rows()} == {"P1", "P2"}
    assert ui.masks() == 3


def test_a_settings_csv_with_invalid_values_explains_the_corrections(ui, tmp_path):
    ui.upload(ui.fakes.slide("a.svs"), ui.fakes.slide("b.svs"))
    ui.upload_settings_csv(
        write_settings_csv(
            tmp_path,
            [
                ["a.svs", "Primary", "F", "Lung", "Not A Subtype", "Biopsy", "a"],
                ["b.svs", "Primary", "Male", "Lung", "LUAD", "Biopsy", "b"],
            ],
        )
    )
    ui.wait_toast("Not A Subtype")
    rows = {r[0]: r for r in ui.table("settings-table")}
    assert rows["a.svs"][2] == ""  # "F" is not Male or Female: left blank
    assert rows["a.svs"][4] == "Unknown"


def test_settings_that_do_not_match_the_slides_are_refused(ui, tmp_path):
    ui.upload(ui.fakes.slide("a.svs"), ui.fakes.slide("b.svs"))
    ui.upload_settings_csv(
        write_settings_csv(
            tmp_path,
            [
                ["a.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "a"],
                ["wrong.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "w"],
            ],
        )
    )
    ui.analyze()
    ui.wait_toast("wrong.svs")
    assert ui.fakes.analysis.calls == []


def test_a_semicolon_separated_settings_csv_from_excel(ui, tmp_path):
    """European Excel writes semicolons (and a BOM); values may contain commas."""
    ui.upload(ui.fakes.slide("a.svs"), ui.fakes.slide("b.svs"))
    path = tmp_path / "settings.csv"
    path.write_text(
        "Slide;Site Type;Sex;Tissue Site;Cancer Subtype;Segmentation Config;Sample ID\n"
        "a.svs;Primary;Female;Lung;LUAD;Biopsy;pt 1, block A\n"
        "b.svs ;Primary;Male;Lung;LUAD;Biopsy;pt 1, block A\n"
        ";;;;;;\n",
        encoding="utf-8-sig",
    )
    ui.upload_settings_csv(str(path))
    rows = {r[0]: r for r in ui.table("settings-table")}
    assert set(rows) == {"a.svs", "b.svs"}
    assert rows["a.svs"][2] == "Female" and rows["b.svs"][2] == "Male"
    assert rows["a.svs"][-1] == "pt 1, block A"


def _three_slides_with_csv(ui, tmp_path):
    ui.upload(ui.fakes.slide("a.svs"), ui.fakes.slide("b.svs"), ui.fakes.slide("c.svs"))
    ui.upload_settings_csv(
        write_settings_csv(
            tmp_path,
            [
                ["a.svs", "Primary", "Female", "Lung", "LUAD", "Biopsy", "P1"],
                ["b.svs", "Primary", "Male", "Lung", "LUAD", "Resection", "P1"],
                ["c.svs", "Metastatic", "Female", "Lung", "LUAD", "Biopsy", "P2"],
            ],
        )
    )
    return {r[0]: r for r in ui.table("settings-table")}


def test_removing_a_slide_keeps_the_others_settings(ui, tmp_path):
    before = _three_slides_with_csv(ui, tmp_path)
    # the list shows name and extension apart ("b", ".svs"); rows keep upload order
    ui.page.locator("#slide-upload tbody tr").nth(1).locator("button").last.click()
    ui.settle()
    after = {r[0]: r for r in ui.table("settings-table")}
    assert set(after) == {"a.svs", "c.svs"}
    assert after["a.svs"] == before["a.svs"] and after["c.svs"] == before["c.svs"]


def test_adding_a_slide_keeps_the_others_settings(ui, tmp_path):
    before = _three_slides_with_csv(ui, tmp_path)
    ui.upload(ui.fakes.slide("d.svs"))
    after = {r[0]: r for r in ui.table("settings-table")}
    assert set(after) == {"a.svs", "b.svs", "c.svs", "d.svs"}
    for name in ("a.svs", "b.svs", "c.svs"):
        assert after[name] == before[name]
    assert after["d.svs"][-1] == "d"  # its own sample, not P1/P2


def test_down_to_one_slide_its_settings_show_in_the_dropdowns(ui, tmp_path):
    """With one slide the table is hidden and the dropdowns are its settings."""
    ui.upload(ui.fakes.slide("a.svs"), ui.fakes.slide("b.svs"))
    ui.upload_settings_csv(
        write_settings_csv(
            tmp_path,
            [
                ["a.svs", "Metastatic", "Male", "Lung", "LUAD", "Resection", "A"],
                ["b.svs", "Primary", "Female", "Ovary", "Unknown", "Biopsy", "B"],
            ],
        )
    )
    ui.page.locator("#slide-upload tbody tr").nth(1).locator("button").last.click()
    ui.settle()
    assert ui.settings() == {
        "Site Type": "Metastatic",
        "Sex": "Male",
        "Tissue Site": "Lung",
        "Cancer Subtype": "Lung Adenocarcinoma (LUAD)",
        "Segmentation Config": "Resection",
    }
    ui.analyze()
    (call,) = ui.fakes.analysis.calls
    assert (call["sex"], call["tissue_site"], call["seg_config"]) == (
        "Male",
        "Lung",
        "Resection",
    )
