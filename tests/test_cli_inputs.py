"""CLI input checks, batch resilience and output files.

Inputs are checked before any model is downloaded or loaded, every problem is
reported at once as ``mosaic: error: ...`` (exit code 2), a batch keeps going
after a failed sample, and the output CSVs say what each column is.
"""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from PIL import Image

MAPS = (
    {"Unknown": "UNK", "Lung Adenocarcinoma (LUAD)": "LUAD"},
    {"UNK": "Unknown", "LUAD": "Lung Adenocarcinoma (LUAD)"},
    ["LUAD"],
)
TISSUE_SITES = ["Unknown", "Liver", "Lung", "Ovary"]
HEADER = (
    "Slide,Site Type,Sex,Tissue Site,Cancer Subtype,Segmentation Config,Sample ID\n"
)


@pytest.fixture(autouse=True)
def _stubs(monkeypatch):
    """No downloads, no models, a fixed tissue-site list."""
    import mosaic.cli.runners as runners

    monkeypatch.setattr(runners, "get_tissue_sites", lambda: TISSUE_SITES)
    monkeypatch.setattr(runners, "get_oncotree_code_name", lambda code: code)
    with (
        patch("mosaic.gradio_app.download_metadata", return_value=MAPS) as metadata,
        patch("mosaic.gradio_app.download_models") as models,
        patch("mosaic.cli.runners.load_all_models") as load_models,
    ):
        yield {"metadata": metadata, "models": models, "load_models": load_models}


@pytest.fixture
def log_messages():
    """Messages the CLI runners log (loguru is mocked in unit tests)."""

    class Messages:
        def __init__(self, mock):
            self.mock = mock

        def __iter__(self):
            return iter(str(c.args[0]) for c in self.mock.method_calls if c.args)

    with patch("mosaic.cli.runners.logger") as mock:
        yield Messages(mock)


def _slide(directory: Path, name: str) -> str:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"slide")
    return str(path)


def _run(argv, capsys):
    """Run ``mosaic argv``; return (exit code or None, stderr)."""
    from mosaic.gradio_app import main

    with patch("sys.argv", ["mosaic", *argv]):
        try:
            main()
            code = None
        except SystemExit as e:
            code = e.code
    return code, capsys.readouterr().err


def _results(code="LUAD", subtype_given=False):
    aeon = pd.DataFrame(
        {"Confidence": [1.0] if subtype_given else [0.8, 0.2]},
        index=pd.Index(
            [code] if subtype_given else [code, "UNK"], name="Cancer Subtype"
        ),
    )
    paladin = pd.DataFrame(
        {
            "Cancer Subtype": [code, code],
            "Biomarker": ["EGFR", "KRAS"],
            "Prob. Present": [0.9, 0.1],
            "Weights": ["Pan-cancer (ATS)"] * 2,
        }
    )
    return Image.new("RGB", (8, 8)), aeon, paladin


# ---------------------------------------------------------------------------
# Arguments and help
# ---------------------------------------------------------------------------


def test_slide_path_and_slide_csv_are_mutually_exclusive(capsys):
    code, err = _run(["--slide-path", "a.svs", "--slide-csv", "b.csv"], capsys)
    assert code == 2
    assert "not allowed with argument" in err


def test_negative_workers_rejected(capsys):
    code, err = _run(["--num-workers", "-1"], capsys)
    assert code == 2 and "must be 0 or more" in err


def test_help_shows_defaults_examples_and_the_sex_rule():
    from mosaic.cli.args import build_parser

    text = " ".join(build_parser().format_help().split())
    assert "default: Primary" in text and "default: ats" in text
    assert "required when the cancer subtype is Unknown" in text
    assert "examples:" in text and "--slide-csv settings.csv" in text
    assert "no effect" in text  # --ihc-subtype
    assert "default: None" not in text


def test_version_names_the_commit(capsys):
    from mosaic.cli.args import build_parser

    with patch("mosaic.build_info.get_build_sha", return_value="0123456789abcdef"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--version"])
    assert capsys.readouterr().out.strip() == "mosaic 0.1.0 (0123456789ab)"


def test_cli_entry_point_does_not_import_torch_until_needed():
    """--help and input errors must not wait ~20 s for torch and Gradio."""
    code = (
        "import sys, mosaic.gradio_app; "
        "print(any(m in sys.modules for m in ('torch', 'gradio')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


# ---------------------------------------------------------------------------
# Single slide
# ---------------------------------------------------------------------------


@pytest.mark.real_slide_check
@pytest.mark.parametrize(
    "make, message",
    [
        (lambda d: str(d / "missing.svs"), "file not found"),
        (lambda d: str(d), "not a file"),
        (lambda d: _slide(d, "notes.txt"), "unsupported file type '.txt'"),
    ],
)
def test_bad_slide_path_fails_before_any_download(
    tmp_path, capsys, _stubs, make, message
):
    code, err = _run(
        [
            "--slide-path",
            make(tmp_path),
            "--sex",
            "Male",
            "--output-dir",
            str(tmp_path / "o"),
        ],
        capsys,
    )
    assert code == 2 and message in err and "Traceback" not in err
    _stubs["metadata"].assert_not_called()
    _stubs["models"].assert_not_called()


@pytest.mark.real_slide_check
def test_unreadable_slide_fails_before_models(tmp_path, capsys, _stubs):
    slide = _slide(tmp_path, "fake.svs")
    with patch(
        "mosaic.slide_validation.slide_read_error",
        return_value="fake.svs is not a readable whole-slide image (Not a TIFF)",
    ):
        code, err = _run(
            [
                "--slide-path",
                slide,
                "--sex",
                "Male",
                "--output-dir",
                str(tmp_path / "o"),
            ],
            capsys,
        )
    assert code == 2 and "not a readable whole-slide image" in err
    _stubs["models"].assert_not_called()
    assert not (tmp_path / "o" / "run_metadata.json").exists()


def test_missing_output_dir_is_a_usage_error(tmp_path, capsys, _stubs):
    code, err = _run(["--slide-path", _slide(tmp_path, "a.svs")], capsys)
    assert code == 2 and "--output-dir is required" in err
    _stubs["metadata"].assert_not_called()


def test_output_dir_that_is_a_file_fails_before_analysis(tmp_path, capsys):
    target = tmp_path / "out.txt"
    target.write_text("x")
    code, err = _run(
        [
            "--slide-path",
            _slide(tmp_path, "a.svs"),
            "--sex",
            "Male",
            "--output-dir",
            str(target),
        ],
        capsys,
    )
    assert code == 2 and "is not a directory" in err


@pytest.mark.parametrize(
    "given", ["luad", "LUAD", "Lung Adenocarcinoma", "lung adenocarcinoma (luad)"]
)
def test_cancer_subtype_matches_codes_and_names_in_any_case(tmp_path, capsys, given):
    with patch(
        "mosaic.cli.runners.analyze_slide", return_value=_results(subtype_given=True)
    ) as analyze:
        code, err = _run(
            [
                "--slide-path",
                _slide(tmp_path, "a.svs"),
                "--cancer-subtype",
                given,
                "--tissue-site",
                "lung",
                "--output-dir",
                str(tmp_path / "o"),
            ],
            capsys,
        )
    assert code is None, err
    args = analyze.call_args.args
    assert args[5] == "Lung Adenocarcinoma (LUAD)"  # no --sex needed: subtype given
    assert args[4] == "Lung"


def test_misspelt_subtype_is_an_error_not_silently_unknown(tmp_path, capsys, _stubs):
    code, err = _run(
        [
            "--slide-path",
            _slide(tmp_path, "a.svs"),
            "--cancer-subtype",
            "LAUD",
            "--output-dir",
            str(tmp_path / "o"),
        ],
        capsys,
    )
    assert code == 2
    assert "unknown cancer subtype 'LAUD'" in err and "LUAD" in err
    _stubs["models"].assert_not_called()


def test_unknown_tissue_site_is_an_error(tmp_path, capsys):
    code, err = _run(
        [
            "--slide-path",
            _slide(tmp_path, "a.svs"),
            "--sex",
            "Male",
            "--tissue-site",
            "Lugn",
            "--output-dir",
            str(tmp_path / "o"),
        ],
        capsys,
    )
    assert code == 2 and "unknown tissue site 'Lugn'" in err


def test_single_slide_outputs(tmp_path, capsys, log_messages):
    out = tmp_path / "o"
    out.mkdir()
    (out / "a_mask.png").write_bytes(b"old")
    with patch("mosaic.cli.runners.analyze_slide", return_value=_results()):
        code, err = _run(
            [
                "--slide-path",
                _slide(tmp_path, "a.svs"),
                "--sex",
                "Female",
                "--output-dir",
                str(out),
            ],
            capsys,
        )
    assert code is None, err
    paladin = pd.read_csv(out / "a_paladin_results.csv")
    assert list(paladin.columns[:2]) == ["Slide", "Cancer Subtype"]
    assert set(paladin["Slide"]) == {"a"}
    aeon = pd.read_csv(out / "a_aeon_results.csv")
    assert list(aeon.columns) == ["Cancer Subtype", "Confidence"]
    assert (
        json.loads((out / "run_metadata.json").read_text())["inputs"]["sex"] == "Female"
    )
    assert any(
        "Replacing 1 existing file(s)" in m and "a_mask.png" in m for m in log_messages
    )


def test_no_aeon_file_when_the_subtype_was_given(tmp_path, capsys, log_messages):
    out = tmp_path / "o"
    out.mkdir()
    (out / "a_aeon_results.csv").write_text("real predictions from an earlier run")
    with patch(
        "mosaic.cli.runners.analyze_slide", return_value=_results(subtype_given=True)
    ):
        code, _ = _run(
            [
                "--slide-path",
                _slide(tmp_path, "a.svs"),
                "--cancer-subtype",
                "LUAD",
                "--output-dir",
                str(out),
            ],
            capsys,
        )
    assert code is None
    # an earlier run's real Aeon predictions are left alone, and not
    # reported as overwritten
    assert (out / "a_aeon_results.csv").read_text().startswith("real predictions")
    assert not any("a_aeon_results.csv" in m for m in log_messages)
    assert (out / "a_paladin_results.csv").exists()


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------


def _csv(directory: Path, rows: list[str], name="settings.csv") -> str:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(r + "\n" for r in rows))
    return str(path)


@pytest.mark.real_slide_check
def test_every_bad_row_is_reported_before_models_load(
    tmp_path, capsys, _stubs, monkeypatch
):
    # paths are checked for real; the slide reader itself is stubbed
    monkeypatch.setattr("mosaic.slide_validation.slide_read_error", lambda p: None)
    _slide(tmp_path, "good.svs")
    csv_path = _csv(
        tmp_path,
        [
            "good.svs,Primary,Female,Lung,Unknown,Biopsy,",
            "missing.svs,Primary,Female,Lung,Unknown,Biopsy,",
            "good.svs,Primary,,Lung,LAUD,Biopsy,",
            "good.svs,Primary,Female,Nowhere,Unknown,Biopsy,",
        ],
    )
    code, err = _run(
        ["--slide-csv", csv_path, "--output-dir", str(tmp_path / "o")], capsys
    )
    assert code == 2 and "Traceback" not in err
    assert "3 problems with the settings CSV" in err
    assert "LAUD" in err and "Nowhere" in err
    _stubs["models"].assert_not_called()
    _stubs["load_models"].assert_not_called()
    assert not (tmp_path / "o" / "run_metadata.json").exists()

    # once the values are fixed, the missing file is reported
    csv_path = _csv(
        tmp_path,
        [
            "good.svs,Primary,Female,Lung,Unknown,Biopsy,",
            "missing.svs,Primary,Female,Lung,Unknown,Biopsy,",
        ],
    )
    code, err = _run(
        ["--slide-csv", csv_path, "--output-dir", str(tmp_path / "o")], capsys
    )
    assert code == 2 and "missing.svs: file not found" in err


@pytest.mark.parametrize(
    "content, message",
    [
        ("", "is empty"),
        (HEADER, "has no slide rows"),
        ("Slide\na.svs\n", "Missing required column"),
    ],
)
def test_unusable_csv_is_reported_before_models_load(
    tmp_path, capsys, _stubs, content, message
):
    path = tmp_path / "s.csv"
    path.write_text(content)
    code, err = _run(
        ["--slide-csv", str(path), "--output-dir", str(tmp_path / "o")], capsys
    )
    assert code == 2 and message in err
    _stubs["load_models"].assert_not_called()


@pytest.mark.real_slide_check
def test_relative_slide_paths_resolve_against_the_csv_folder(tmp_path, monkeypatch):
    from mosaic.cli.validation import resolve_csv_slide_path

    csv_dir = tmp_path / "project"
    _slide(csv_dir, "slides/a.svs")
    csv_path = csv_dir / "settings.csv"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert resolve_csv_slide_path("slides/a.svs", csv_path) == csv_dir / "slides/a.svs"
    # older CSVs written for the current directory still work
    _slide(elsewhere, "b.svs")
    assert resolve_csv_slide_path("b.svs", csv_path) == elsewhere / "b.svs"
    # absolute paths are used as given
    assert resolve_csv_slide_path("/x/c.svs", csv_path) == Path("/x/c.svs")


def test_failed_sample_does_not_lose_the_batch(tmp_path, capsys, log_messages):
    out = tmp_path / "o"
    for name in ("a.svs", "b.svs", "c.svs"):
        _slide(tmp_path, name)
    csv_path = _csv(
        tmp_path,
        [
            "a.svs,Primary,Female,Lung,Unknown,Biopsy,A",
            "b.svs,Primary,Female,Lung,Unknown,Biopsy,B",
            "c.svs,Primary,Female,Lung,LUAD,Biopsy,C",
        ],
    )
    written_before_b = []

    def analyze(slide_path, **kwargs):
        name = Path(slide_path).name
        if name == "b.svs":
            written_before_b.append((out / "A_paladin_results.csv").exists())
            raise RuntimeError("CUDA error: out of memory\nmore detail")
        return _results(subtype_given=name == "c.svs")

    with patch("mosaic.cli.runners.analyze_slide", side_effect=analyze):
        code, err = _run(["--slide-csv", csv_path, "--output-dir", str(out)], capsys)

    assert code == 1
    assert written_before_b == [True]  # A's files were written as soon as it finished
    assert (out / "C_paladin_results.csv").exists()
    assert not (out / "B_paladin_results.csv").exists()
    assert not (out / "C_aeon_results.csv").exists()  # subtype given: Aeon not run
    combined = pd.read_csv(out / "combined_paladin_results.csv")
    assert set(combined["Slide"]) == {"A", "C"}
    aeon = pd.read_csv(out / "combined_aeon_results.csv")
    assert list(aeon.columns) == ["Cancer Subtype", "A"]  # labelled; no fake C column
    assert any(
        "2/3 samples succeeded" in m and "B (CUDA error: out of memory)" in m
        for m in log_messages
    )
    # one line per failure on the terminal; the traceback goes to a log file
    assert not log_messages.mock.opt.called
    error_log = (out / "failed_samples.log").read_text()
    assert "=== B" in error_log and "Traceback" in error_log
    assert "RuntimeError: CUDA error: out of memory" in error_log


def test_grouped_sample_is_written_under_its_sample_id(tmp_path, capsys):
    out = tmp_path / "o"
    for name in ("a.svs", "b.svs"):
        _slide(tmp_path, name)
    csv_path = _csv(
        tmp_path,
        [
            "a.svs,Primary,Female,Lung,Unknown,Biopsy,pt/01",
            "b.svs,Primary,Female,Lung,Unknown,Biopsy,pt/01",
        ],
    )
    mask, aeon, paladin = _results()
    feature_mock = MagicMock()
    with (
        patch(
            "mosaic.cli.runners.extract_slide_features",
            return_value=(mask, feature_mock, MagicMock()),
        ),
        patch(
            "mussel.utils.feature_extract.aggregate_sample_features",
            return_value={"pt/01": (MagicMock(shape=(8, 3)), None)},
            create=True,
        ),
        patch("mosaic.inference.data.encode_sex", return_value=1),
        patch("mosaic.inference.data.encode_tissue_site", return_value=0),
        patch(
            "mosaic.cli.runners.run_inference_from_features",
            return_value=(aeon, paladin),
        ),
    ):
        code, err = _run(["--slide-csv", csv_path, "--output-dir", str(out)], capsys)
    assert code is None, err
    assert (out / "pt_01_paladin_results.csv").exists()  # "/" made safe
    assert set(pd.read_csv(out / "combined_paladin_results.csv")["Slide"]) == {"pt/01"}
    assert (out / "000_a_mask.png").exists() and (out / "001_b_mask.png").exists()


def test_optimus_download_message_only_when_downloading(log_messages):
    import mosaic.model_download as md

    with patch("huggingface_hub.try_to_load_from_cache", return_value="/cache/file"):
        assert md._optimus_cached() is True
    with patch("huggingface_hub.try_to_load_from_cache", return_value=None):
        assert md._optimus_cached() is False


def test_numeric_sample_ids_group_slides_including_zero(tmp_path, capsys):
    """An all-numeric Sample ID column is read as ints; 0 is an ID, not blank."""
    from mosaic.cli.runners import _sample_groups

    settings = pd.DataFrame(
        {"Slide": ["a.svs", "b.svs", "c.svs", "d.svs"], "Sample ID": [0, 0, 1, 1]}
    )
    groups = _sample_groups(settings)
    assert {k: [s for _, s, _ in v] for k, v in groups.items()} == {
        "0": ["a.svs", "b.svs"],
        "1": ["c.svs", "d.svs"],
    }


def test_sample_ids_that_share_a_file_name_are_refused(tmp_path, capsys, _stubs):
    for name in ("a.svs", "b.svs"):
        _slide(tmp_path, name)
    csv_path = _csv(
        tmp_path,
        [
            "a.svs,Primary,Female,Lung,LUAD,Biopsy,pt 1",
            "b.svs,Primary,Female,Lung,LUAD,Biopsy,pt_1",
        ],
    )
    code, err = _run(
        ["--slide-csv", csv_path, "--output-dir", str(tmp_path / "o")], capsys
    )
    assert code == 2
    assert "share output file names" in err and "'pt 1'" in err
    _stubs["load_models"].assert_not_called()


def test_a_rerun_removes_results_it_will_not_rewrite(tmp_path, capsys):
    """Old files must not sit next to a new run's results looking current."""
    out = tmp_path / "o"
    out.mkdir()
    for stale in ("combined_aeon_results.csv", "A_aeon_results.csv"):
        (out / stale).write_text("old")
    _slide(tmp_path, "a.svs")
    # subtype now given: this run writes no Aeon files
    csv_path = _csv(tmp_path, ["a.svs,Primary,Female,Lung,LUAD,Biopsy,A"])
    with patch(
        "mosaic.cli.runners.analyze_slide", return_value=_results(subtype_given=True)
    ):
        code, err = _run(["--slide-csv", csv_path, "--output-dir", str(out)], capsys)
    assert code is None, err
    assert not (out / "combined_aeon_results.csv").exists()
    assert not (out / "A_aeon_results.csv").exists()
    assert (out / "A_paladin_results.csv").exists()


def test_memory_is_released_after_a_failed_sample(tmp_path, capsys, _stubs):
    for name in ("a.svs", "b.svs"):
        _slide(tmp_path, name)
    csv_path = _csv(
        tmp_path,
        [
            "a.svs,Primary,Female,Lung,LUAD,Biopsy,A",
            "b.svs,Primary,Female,Lung,LUAD,Biopsy,B",
        ],
    )
    cache = _stubs["load_models"].return_value

    def analyze(slide_path, **kwargs):
        if Path(slide_path).name == "a.svs":
            raise RuntimeError("CUDA error: out of memory")
        return _results(subtype_given=True)

    with (
        patch("mosaic.cli.runners.analyze_slide", side_effect=analyze),
        patch("mosaic.health.release_memory") as release,
    ):
        code, _ = _run(
            ["--slide-csv", csv_path, "--output-dir", str(tmp_path / "o")], capsys
        )
    assert code == 1
    cache.cleanup_paladin.assert_called_once()
    release.assert_called_once()
    cache.cleanup.assert_called_once()


@pytest.mark.real_slide_check
def test_unreadable_slide_message_reads_cleanly(tmp_path, monkeypatch):
    from mosaic.cli import validation

    path = Path(_slide(tmp_path, "x.svs"))
    monkeypatch.setattr(
        "mosaic.slide_validation.slide_read_error",
        lambda p: "x.svs is not a readable whole-slide image (TiffFileError: not a TIFF file)",
    )
    assert validation.slide_problem(path) == (
        f"{path}: is not a readable whole-slide image (TiffFileError: not a TIFF file)"
    )


@pytest.mark.parametrize(
    "argv, field, value",
    [
        (["--sex", "female"], "sex", "Female"),
        (["--segmentation-config", "tcga"], "segmentation_config", "TCGA"),
        (["--paladin-weights", "SUBTYPE"], "paladin_weights", "subtype"),
        (["--site-type", "metastatic"], "site_type", "Metastatic"),
    ],
)
def test_choice_options_accept_any_case(argv, field, value):
    from mosaic.cli.args import build_parser

    assert getattr(build_parser().parse_args(argv), field) == value


def test_an_unknown_choice_is_still_refused(capsys):
    from mosaic.cli.args import build_parser

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--sex", "femme"])
    assert exc.value.code == 2
    assert "invalid choice: 'femme'" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--slide-path", "--slide-csv"])
def test_a_repeated_input_option_is_refused(option, capsys):
    from mosaic.cli.args import build_parser

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([option, "a", option, "b"])
    assert exc.value.code == 2
    assert "given more than once" in capsys.readouterr().err


def test_a_slide_without_tissue_fails_the_single_slide_run(
    tmp_path, capsys, log_messages
):
    _slide(tmp_path, "blank.svs")
    with patch("mosaic.cli.runners.analyze_slide", return_value=(None, None, None)):
        code, _ = _run(
            [
                "--slide-path",
                str(tmp_path / "blank.svs"),
                "--output-dir",
                str(tmp_path / "o"),
                "--cancer-subtype",
                "LUAD",
            ],
            capsys,
        )
    assert code == 1
    assert any("No tissue found" in m for m in log_messages)
    assert not (tmp_path / "o" / "blank_paladin_results.csv").exists()
    assert not (tmp_path / "o" / "run_metadata.json").exists()  # no orphan


def test_a_slide_without_tissue_fails_its_batch_sample(tmp_path, capsys, log_messages):
    for name in ("blank.svs", "real.svs"):
        _slide(tmp_path, name)
    csv_path = _csv(
        tmp_path,
        [
            "blank.svs,Primary,Female,Lung,LUAD,Biopsy,blank",
            "real.svs,Primary,Female,Lung,LUAD,Biopsy,real",
        ],
    )

    def analyze(slide_path, **kwargs):
        if Path(slide_path).name == "blank.svs":
            return None, None, None
        return _results(subtype_given=True)

    with patch("mosaic.cli.runners.analyze_slide", side_effect=analyze):
        code, _ = _run(
            ["--slide-csv", csv_path, "--output-dir", str(tmp_path / "o")], capsys
        )
    assert code == 1
    assert any(
        "1/2 samples succeeded" in m and "no tissue found in blank.svs" in m
        for m in log_messages
    )


def test_skip_model_download_finds_cached_models_from_any_directory(
    tmp_path, monkeypatch
):
    """It used to read data/ relative to the current directory."""
    import mosaic.data_directory as data_directory
    import mosaic.gradio_app as gradio_app

    cache = tmp_path / "hf_snapshot"
    cache.mkdir()
    (cache / "paladin_model_map.csv").write_text(
        "cancer_subtype,target,model\nLUAD,EGFR,x\n"
    )
    for name in ("ctranspath.pth", "aeon_model.pkl", "marker_classifier.pkl"):
        (cache / name).write_bytes(b"model")
    monkeypatch.chdir(tmp_path)  # no data/ here
    monkeypatch.setattr(data_directory, "_MODEL_DATA_DIR", None)
    # setenv first, so the delete is undone even if the variable was unset
    # (set_data_directory writes it)
    monkeypatch.setenv("MOSAIC_DATA_DIR", "unset")
    monkeypatch.delenv("MOSAIC_DATA_DIR")
    with patch("huggingface_hub.snapshot_download", return_value=str(cache)) as snap:
        assert gradio_app._cached_model_data() == cache
    assert snap.call_args.kwargs["local_files_only"] is True
    assert data_directory.get_data_directory() == cache


def test_skip_model_download_without_cached_models_is_a_clear_error(
    tmp_path, monkeypatch, capsys
):
    import mosaic.data_directory as data_directory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_directory, "_MODEL_DATA_DIR", None)
    # setenv first, so the delete is undone even if the variable was unset
    # (set_data_directory writes it)
    monkeypatch.setenv("MOSAIC_DATA_DIR", "unset")
    monkeypatch.delenv("MOSAIC_DATA_DIR")
    _slide(tmp_path, "a.svs")
    with patch("huggingface_hub.snapshot_download", side_effect=OSError("not cached")):
        code, err = _run(
            [
                "--skip-model-download",
                "--slide-path",
                str(tmp_path / "a.svs"),
                "--output-dir",
                str(tmp_path / "o"),
                "--cancer-subtype",
                "LUAD",
            ],
            capsys,
        )
    assert code == 2
    assert "--download-models-only" in err


def test_skip_model_download_ignores_a_csv_only_data_folder(tmp_path, monkeypatch):
    """The Docker image ships only the CSVs in /app/data; the models are in
    the Hugging Face cache."""
    import mosaic.data_directory as data_directory
    import mosaic.gradio_app as gradio_app

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "paladin_model_map.csv").write_text("cancer_subtype\nLUAD\n")
    cache = tmp_path / "snapshot"
    cache.mkdir()
    for name in gradio_app._REQUIRED_MODEL_FILES:
        (cache / name).write_text("x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_directory, "_MODEL_DATA_DIR", None)
    monkeypatch.setenv("MOSAIC_DATA_DIR", "unset")
    monkeypatch.delenv("MOSAIC_DATA_DIR")
    with patch("huggingface_hub.snapshot_download", return_value=str(cache)):
        assert gradio_app._cached_model_data() == cache


def test_skip_model_download_refuses_a_metadata_only_snapshot(tmp_path, monkeypatch):
    import mosaic.data_directory as data_directory
    import mosaic.gradio_app as gradio_app

    cache = tmp_path / "snapshot"
    cache.mkdir()
    (cache / "paladin_model_map.csv").write_text("cancer_subtype\nLUAD\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_directory, "_MODEL_DATA_DIR", None)
    monkeypatch.setenv("MOSAIC_DATA_DIR", "unset")
    monkeypatch.delenv("MOSAIC_DATA_DIR")
    with patch("huggingface_hub.snapshot_download", return_value=str(cache)):
        with pytest.raises(gradio_app.ModelsNotCachedError, match="incomplete"):
            gradio_app._cached_model_data()


def test_ctrl_c_keeps_finished_samples_and_exits_130(tmp_path, capsys, log_messages):
    out = tmp_path / "o"
    for name in ("a.svs", "b.svs", "c.svs"):
        _slide(tmp_path, name)
    csv_path = _csv(
        tmp_path,
        [
            "a.svs,Primary,Female,Lung,LUAD,Biopsy,A",
            "b.svs,Primary,Female,Lung,LUAD,Biopsy,B",
            "c.svs,Primary,Female,Lung,LUAD,Biopsy,C",
        ],
    )

    def analyze(slide_path, **kwargs):
        if Path(slide_path).name == "b.svs":
            raise KeyboardInterrupt
        return _results(subtype_given=True)

    with patch("mosaic.cli.runners.analyze_slide", side_effect=analyze):
        code, err = _run(["--slide-csv", csv_path, "--output-dir", str(out)], capsys)
    assert code == 130
    assert "interrupted" in err and "Traceback" not in err
    assert (out / "A_paladin_results.csv").exists()
    assert set(pd.read_csv(out / "combined_paladin_results.csv")["Slide"]) == {"A"}
    assert not (out / "C_paladin_results.csv").exists()
    assert any("Interrupted after 1/3 samples" in m for m in log_messages)


def test_ctrl_c_during_a_single_slide_exits_130(tmp_path, capsys):
    _slide(tmp_path, "a.svs")
    with patch("mosaic.cli.runners.analyze_slide", side_effect=KeyboardInterrupt):
        code, err = _run(
            [
                "--slide-path",
                str(tmp_path / "a.svs"),
                "--output-dir",
                str(tmp_path / "o"),
                "--cancer-subtype",
                "LUAD",
            ],
            capsys,
        )
    assert code == 130 and "interrupted" in err


def test_ctrl_c_with_an_abbreviated_flag_exits_130(tmp_path, capsys):
    """argparse accepts --slide-p for --slide-path."""
    _slide(tmp_path, "a.svs")
    with patch("mosaic.cli.runners.analyze_slide", side_effect=KeyboardInterrupt):
        code, err = _run(
            [
                "--slide-p",
                str(tmp_path / "a.svs"),
                "--output-dir",
                str(tmp_path / "o"),
                "--cancer-subtype",
                "LUAD",
            ],
            capsys,
        )
    assert code == 130 and "interrupted" in err


def test_ctrl_c_is_held_until_the_block_finishes():
    import os
    import signal

    from mosaic.cli.runners import _deferred_interrupt

    finished = []
    with pytest.raises(KeyboardInterrupt):
        with _deferred_interrupt():
            os.kill(os.getpid(), signal.SIGINT)
            finished.append(True)  # still runs
    assert finished == [True]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_a_second_ctrl_c_during_cleanup_still_writes_the_combined_files(
    tmp_path, capsys, _stubs
):
    import os
    import signal

    out = tmp_path / "o"
    for name in ("a.svs", "b.svs"):
        _slide(tmp_path, name)
    csv_path = _csv(
        tmp_path,
        [
            "a.svs,Primary,Female,Lung,LUAD,Biopsy,A",
            "b.svs,Primary,Female,Lung,LUAD,Biopsy,B",
        ],
    )
    cache = _stubs["load_models"].return_value
    cache.cleanup.side_effect = lambda: os.kill(os.getpid(), signal.SIGINT)

    def analyze(slide_path, **kwargs):
        if Path(slide_path).name == "b.svs":
            raise KeyboardInterrupt
        return _results(subtype_given=True)

    with patch("mosaic.cli.runners.analyze_slide", side_effect=analyze):
        code, _ = _run(["--slide-csv", csv_path, "--output-dir", str(out)], capsys)
    assert code == 130
    assert set(pd.read_csv(out / "combined_paladin_results.csv")["Slide"]) == {"A"}


def test_an_interrupted_write_leaves_no_partial_file(tmp_path):
    from mosaic.cli.runners import _write_csv

    path = tmp_path / "x.csv"

    def write_then_fail(self, target, **kwargs):
        Path(target).write_text("Slide,Biomarker\nA,EG")  # cut off
        raise KeyboardInterrupt

    with patch.object(pd.DataFrame, "to_csv", write_then_fail):
        with pytest.raises(KeyboardInterrupt):
            _write_csv(pd.DataFrame({"Slide": ["A"]}), path)
    assert not path.exists()
    _write_csv(pd.DataFrame({"Slide": ["A"]}), path)
    assert path.read_text().splitlines() == ["Slide", "A"]
    assert not (tmp_path / "x.csv.part").exists()
