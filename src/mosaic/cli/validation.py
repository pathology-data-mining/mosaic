"""Check CLI inputs before any model is downloaded or loaded.

A mistyped path, an unreadable slide or a misspelt cancer subtype used to
surface as a traceback, sometimes only after a multi-gigabyte model download
or a finished analysis. Everything here runs first and reports every problem
at once.

Import-light on purpose (no torch, Gradio or models): ``mosaic --help`` and
input errors should answer in about a second.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from loguru import logger

SLIDE_EXTENSIONS = (".svs", ".tif", ".tiff")
SITE_TYPES = ("Primary", "Metastatic")
SEGMENTATION_CONFIGS = ("Biopsy", "Resection", "TCGA")


class CliInputError(ValueError):
    """Bad CLI input; reported as ``mosaic: error: ...`` with exit code 2."""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def slide_problem(path, read: bool = True) -> str | None:
    """Why ``path`` cannot be analysed as a slide, or None if it can.

    Args:
        path: Slide path.
        read: Also open the slide and decode a region (slower: imports the
            slide reader). Without it only the path and extension are checked.
    """
    path = Path(path)
    if not path.exists():
        return f"{path}: file not found"
    if not path.is_file():
        return f"{path}: not a file"
    if path.suffix.lower() not in SLIDE_EXTENSIONS:
        return (
            f"{path}: unsupported file type '{path.suffix}' "
            f"(use {', '.join(SLIDE_EXTENSIONS)})"
        )
    if read:
        from mosaic.slide_validation import slide_read_error

        error = slide_read_error(path)
        if error:
            # slide_read_error names the file itself; say it once, by its path
            reason = (
                error[len(path.name) :].lstrip(" :")
                if error.startswith(path.name)
                else error
            )
            return f"{path}: {reason}"
    return None


def output_dir_problem(output_dir: str | None) -> str | None:
    """Why results cannot be written to ``output_dir``, or None."""
    if not output_dir:
        return "--output-dir is required with --slide-path or --slide-csv"
    path = Path(output_dir)
    if path.exists():
        if not path.is_dir():
            return f"--output-dir {output_dir} exists and is not a directory"
        if not os.access(path, os.W_OK):
            return f"--output-dir {output_dir} is not writable"
        return None
    parent = next((p for p in path.parents if p.exists()), Path("."))
    if not parent.is_dir() or not os.access(parent, os.W_OK):
        return f"--output-dir {output_dir} cannot be created ({parent} is not writable)"
    return None


def resolve_csv_slide_path(slide: str, csv_path: str | Path) -> Path:
    """A slide path from a settings CSV: absolute paths as given; relative
    paths against the CSV's folder, or else the current directory (older
    CSVs were written for that), preferring whichever exists."""
    path = Path(str(slide)).expanduser()
    if path.is_absolute():
        return path
    beside_csv = Path(csv_path).resolve().parent / path
    if beside_csv.exists():
        if path.exists() and path.resolve() != beside_csv.resolve():
            logger.warning(
                f"{slide} exists both beside the CSV and in the current "
                f"directory; using {beside_csv}"
            )
        return beside_csv
    return path.resolve() if path.exists() else beside_csv


# ---------------------------------------------------------------------------
# Settings values
# ---------------------------------------------------------------------------


def is_blank(value) -> bool:
    """Empty, None or NaN (as read from a CSV)."""
    return (
        value is None
        or (isinstance(value, float) and pd.isna(value))
        or (str(value).strip() in ("", "nan", "None"))
    )


def match_cancer_subtype(value, cancer_subtype_name_map: dict) -> str | None:
    """The display name for a subtype given as an OncoTree code, a display
    name or the name without its code, in any case; "Unknown" for a blank or
    "Unknown"; None if it matches nothing."""
    if is_blank(value) or str(value).strip().lower() in ("unknown", "unk"):
        return "Unknown"
    text = str(value).strip().lower()
    for name, code in cancer_subtype_name_map.items():
        if name == "Unknown":
            continue
        if text in (str(code).lower(), name.lower(), name.rsplit(" (", 1)[0].lower()):
            return name
    return None


def _match_choice(value, choices) -> str | None:
    text = str(value).strip().lower()
    return next((c for c in choices if c.lower() == text), None)


def canonicalize_settings(
    settings_df: pd.DataFrame,
    cancer_subtype_name_map: dict,
    tissue_sites: list[str],
    sex_options: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Map CLI/CSV values to the canonical ones, case-insensitively.

    Unlike the web UI, which corrects bad values and warns, the CLI refuses
    them: a misspelt subtype silently becoming Unknown would run Aeon instead
    of the panel the user asked for.

    Returns:
        ``(settings, errors)``: a copy with canonical values, and one message
        per unrecognised value.
    """
    settings = settings_df.copy()
    errors = []
    names = sorted(n for n in cancer_subtype_name_map if n != "Unknown")
    codes = sorted(str(c) for n, c in cancer_subtype_name_map.items() if n != "Unknown")
    for idx, row in settings.iterrows():
        slide = Path(str(row["Slide"])).name

        subtype = match_cancer_subtype(row["Cancer Subtype"], cancer_subtype_name_map)
        if subtype is None:
            errors.append(
                f"{slide}: unknown cancer subtype '{row['Cancer Subtype']}' "
                f"(use Unknown, an OncoTree code: {', '.join(codes)}, or a name "
                f"such as '{names[0] if names else 'Unknown'}')"
            )
        else:
            settings.at[idx, "Cancer Subtype"] = subtype

        site = row["Tissue Site"]
        if is_blank(site):
            settings.at[idx, "Tissue Site"] = "Unknown"
        else:
            matched = _match_choice(site, tissue_sites)
            if matched is None:
                errors.append(
                    f"{slide}: unknown tissue site '{site}' "
                    f"(use one of: {', '.join(tissue_sites)})"
                )
            else:
                settings.at[idx, "Tissue Site"] = matched

        sex = row["Sex"]
        if is_blank(sex) or str(sex).strip().lower() == "unknown":
            settings.at[idx, "Sex"] = ""
        else:
            matched = _match_choice(sex, sex_options)
            if matched is None:
                errors.append(
                    f"{slide}: unknown sex '{sex}' (use {' or '.join(sex_options)}, "
                    "or leave it blank when the cancer subtype is given)"
                )
            else:
                settings.at[idx, "Sex"] = matched

        for column, choices, default in (
            ("Site Type", SITE_TYPES, "Primary"),
            ("Segmentation Config", SEGMENTATION_CONFIGS, "Biopsy"),
        ):
            value = row[column]
            if is_blank(value):
                settings.at[idx, column] = default
                continue
            matched = _match_choice(value, choices)
            if matched is None:
                errors.append(
                    f"{slide}: unknown {column.lower()} '{value}' "
                    f"(use {', '.join(choices)})"
                )
            else:
                settings.at[idx, column] = matched
    return settings, errors


def sex_problems(settings_df: pd.DataFrame, scope: str = "slide") -> list[str]:
    """Rows where Aeon must infer the subtype but no sex is given."""
    problems = []
    for _, row in settings_df.iterrows():
        if row["Cancer Subtype"] in ("Unknown", None, "") and is_blank(row["Sex"]):
            where = (
                "single-slide processing"
                if scope == "single"
                else f"slide '{Path(str(row['Slide'])).name}'"
            )
            problems.append(
                f"Sex is required for {where} when Cancer Subtype is Unknown "
                "(Aeon inference required). Please provide Male or Female."
            )
    return problems


# ---------------------------------------------------------------------------
# Settings CSV
# ---------------------------------------------------------------------------


def read_settings_csv(csv_path: str, loader=None) -> pd.DataFrame:
    """Load a settings CSV, with clear errors for the ways it can be unusable.

    Args:
        csv_path: The CSV given with --slide-csv.
        loader: CSV loader (default :func:`mosaic.settings.load_settings`).
    """
    if loader is None:
        from mosaic.settings import load_settings as loader

    path = Path(csv_path)
    if not path.is_file():
        raise CliInputError(f"settings CSV {csv_path} not found")
    try:
        settings = loader(str(path))
    except pd.errors.EmptyDataError as e:
        raise CliInputError(f"settings CSV {csv_path} is empty") from e
    except pd.errors.ParserError as e:
        raise CliInputError(f"settings CSV {csv_path} could not be parsed: {e}") from e
    except ValueError as e:
        raise CliInputError(f"settings CSV {csv_path}: {e}") from e
    if settings.empty:
        raise CliInputError(f"settings CSV {csv_path} has no slide rows")
    return settings


def check_paths(settings_df: pd.DataFrame, read: bool = True) -> list[str]:
    """One message per row whose slide cannot be analysed."""
    problems = []
    for _, row in settings_df.iterrows():
        problem = slide_problem(row["Slide"], read=read)
        if problem:
            problems.append(problem)
    return problems


def format_problems(problems: list[str], what: str) -> str:
    """Join several problems into one message."""
    if len(problems) == 1:
        return problems[0]
    lines = "\n".join(f"  - {p}" for p in problems)
    return f"{len(problems)} problems with {what}:\n{lines}"
