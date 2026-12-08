"""Pure slide-analysis settings — constants, loading, and normalization.

This module has **no Gradio dependency** and can be safely imported from CLI
code, background workers, and tests without triggering the Gradio import chain.

UI code that needs to surface validation feedback through Gradio components
should use :func:`mosaic.ui.utils.validate_settings`, which wraps
:func:`normalize_settings` with ``gr.Warning`` / ``gr.skip`` semantics.
"""

from pathlib import Path

import pandas as pd
from loguru import logger

from mosaic.data_directory import get_data_directory

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IHC_SUBTYPES = ["", "HR+/HER2+", "HR+/HER2-", "HR-/HER2+", "HR-/HER2-"]
SEX_OPTIONS = ["Male", "Female"]

# Which Paladin weights to use for each (cancer subtype, target):
# "ats" — pan-cancer Paladin-ATS models trained jointly on many OncoTree codes
#         (default); falls back to subtype-specific weights where no ATS model
#         covers the subtype.
# "subtype" — the original subtype-specific models.
PALADIN_WEIGHTS = ("ats", "subtype")
DEFAULT_PALADIN_WEIGHTS = "ats"
# Display labels, used for the UI switch and the "Weights" result column.
PALADIN_WEIGHTS_LABELS = {"ats": "Pan-cancer (ATS)", "subtype": "Subtype-specific"}

SETTINGS_COLUMNS = [
    "Slide",
    "Site Type",
    "Sex",
    "Tissue Site",
    "Cancer Subtype",
    # "IHC Subtype",  # Not yet in use
    "Segmentation Config",
    "Sample ID",  # Optional: slides sharing a Sample ID are aggregated before inference
]

# ---------------------------------------------------------------------------
# Tissue-site helper
# ---------------------------------------------------------------------------

_tissue_site_list = None


def get_tissue_sites() -> list[str]:
    """Return the list of valid tissue site names.

    Loads ``tissue_site_original_to_idx.csv`` from the data directory on first
    call and caches the result.  Falls back to ``["Unknown"]`` and emits a log
    warning if the file is not found (e.g. models not yet downloaded).

    Returns:
        Sorted list of tissue site names, always starting with ``"Unknown"``.
    """
    global _tissue_site_list
    if _tissue_site_list is not None:
        return _tissue_site_list

    try:
        data_dir = get_data_directory()
        tissue_site_map_path = data_dir / "tissue_site_original_to_idx.csv"
        df = pd.read_csv(tissue_site_map_path)
        _tissue_site_list = ["Unknown"] + sorted(df["TISSUE_SITE"].unique().tolist())
    except FileNotFoundError:
        logger.warning(
            f"Tissue site mapping file not found at {tissue_site_map_path}. "
            "Only 'Unknown' will be available for tissue site selection. "
            "Ensure the model data files are downloaded from the model repository."
        )
        _tissue_site_list = ["Unknown"]

    return _tissue_site_list


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------


def _csv_separator(source) -> str:
    """ "," unless the header line has no comma but a semicolon or a tab.

    Decided from the header alone, before parsing: values may contain
    commas (a file name, a decimal comma) in a semicolon- or tab-separated file.
    """
    if hasattr(source, "read"):
        position = source.tell()
        header = source.readline()
        source.seek(position)
    else:
        with open(source, encoding="utf-8-sig", errors="replace") as f:
            header = f.readline()
    if isinstance(header, bytes):
        header = header.decode("utf-8", errors="replace")
    if "," not in header:
        for sep in (";", "\t"):
            if sep in header:
                return sep
    return ","


def _read_settings_csv(source) -> pd.DataFrame:
    """Read a settings CSV as spreadsheet programs write them.

    - Semicolon- or tab-separated files (e.g. Excel in many European locales)
      are read with that separator; read as commas they have one column.
    - Spaces around column names and text values are removed.
    - Rows that are entirely blank (often left at the end) are dropped.
    """
    settings_df = pd.read_csv(source, na_filter=False, sep=_csv_separator(source))
    settings_df.columns = [str(c).strip() for c in settings_df.columns]
    if settings_df.empty:
        return settings_df
    settings_df = settings_df.apply(
        lambda column: column.map(lambda v: v.strip() if isinstance(v, str) else v)
    )
    blank = settings_df.apply(
        lambda row: all(str(v).strip() == "" for v in row), axis=1
    )
    return settings_df[~blank].reset_index(drop=True)


def load_settings(slide_csv_path: str) -> pd.DataFrame:
    """Load slide analysis settings from a CSV file.

    Ensures all required columns are present, adding safe defaults for optional
    columns when absent, and backfills blank Sample IDs from slide filename
    stems.

    Args:
        slide_csv_path: Path to the settings CSV.

    Returns:
        ``pd.DataFrame`` with exactly the columns in :data:`SETTINGS_COLUMNS`.

    Raises:
        ValueError: If one or more required columns are missing from the CSV.
    """
    settings_df = _read_settings_csv(slide_csv_path)
    if "Segmentation Config" not in settings_df.columns:
        settings_df["Segmentation Config"] = "Biopsy"
    if "Cancer Subtype" not in settings_df.columns:
        settings_df["Cancer Subtype"] = "Unknown"
    if "Sex" not in settings_df.columns:
        settings_df["Sex"] = ""
    if "Tissue Site" not in settings_df.columns:
        settings_df["Tissue Site"] = "Unknown"
    if "Sample ID" not in settings_df.columns:
        settings_df["Sample ID"] = ""
    required = [c for c in SETTINGS_COLUMNS if c != "Sample ID"]
    missing_columns = [c for c in required if c not in settings_df.columns]
    if missing_columns:
        raise ValueError(
            "Missing required column(s) in CSV file: " + ", ".join(missing_columns)
        )
    settings_df = settings_df[SETTINGS_COLUMNS]
    return fill_blank_sample_ids(settings_df)


# ---------------------------------------------------------------------------
# Pure normalization (no Gradio)
# ---------------------------------------------------------------------------


def normalize_settings(
    settings_df: pd.DataFrame,
    cancer_subtype_name_map: dict,
    cancer_subtypes: list,
    reversed_cancer_subtype_name_map: dict,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and normalize slide analysis settings.

    Corrects invalid field values to safe defaults and collects a human-readable
    warning message for every correction made.  Never raises; all errors are
    handled gracefully.

    The caller is responsible for surfacing the warnings in an appropriate way
    — ``gr.Warning`` in UI code, ``logger.warning`` in CLI code.

    Args:
        settings_df: DataFrame whose columns already match
            :data:`SETTINGS_COLUMNS` (i.e. after :func:`load_settings`).
        cancer_subtype_name_map: Mapping of display names → oncotree codes,
            e.g. ``{"Unknown": "UNK", "Lung Adenocarcinoma (LUAD)": "LUAD"}``.
        cancer_subtypes: List of valid oncotree code strings (e.g. ``["LUAD"]``).
        reversed_cancer_subtype_name_map: Inverse of *cancer_subtype_name_map*.

    Returns:
        ``(normalized_df, warnings)`` where *normalized_df* is a new DataFrame
        with corrected values and *warnings* is a (possibly empty) list of
        human-readable warning strings.
    """
    settings_df = settings_df.copy()
    warnings: list[str] = []
    tissue_sites = get_tissue_sites()

    for idx, row in settings_df.iterrows():
        slide_name = row["Slide"]
        subtype = row["Cancer Subtype"]

        # Normalize raw oncotree code → display name
        if subtype in cancer_subtypes:
            settings_df.at[idx, "Cancer Subtype"] = reversed_cancer_subtype_name_map[
                subtype
            ]
        if settings_df.at[idx, "Cancer Subtype"] not in cancer_subtype_name_map:
            warnings.append(
                f"{slide_name}: cancer subtype '{subtype}' is not recognised, so "
                "it was set to Unknown and Aeon will predict it. Use an OncoTree "
                "code (e.g. LUAD) or a name from the Cancer Subtype list."
            )
            settings_df.at[idx, "Cancer Subtype"] = "Unknown"

        if row["Site Type"] not in ["Metastatic", "Primary"]:
            warnings.append(
                f"{slide_name}: site type '{row['Site Type']}' is not "
                "Primary or Metastatic, so it was set to Primary."
            )
            settings_df.at[idx, "Site Type"] = "Primary"

        sex_value = row["Sex"]
        if sex_value == "Unknown":
            # Silently convert legacy "Unknown" to the canonical empty string
            settings_df.at[idx, "Sex"] = ""
        elif sex_value and sex_value not in SEX_OPTIONS:
            warnings.append(
                f"{slide_name}: sex '{sex_value}' is not "
                f"{' or '.join(SEX_OPTIONS)}, so it was left blank."
            )
            settings_df.at[idx, "Sex"] = ""

        if row["Tissue Site"] not in tissue_sites:
            warnings.append(
                f"{slide_name}: tissue site '{row['Tissue Site']}' is not "
                "recognised, so it was set to Unknown (see the Tissue Site list)."
            )
            settings_df.at[idx, "Tissue Site"] = "Unknown"

        if row["Segmentation Config"] not in ["Biopsy", "Resection", "TCGA"]:
            warnings.append(
                f"{slide_name}: segmentation config "
                f"'{row['Segmentation Config']}' is not Biopsy, Resection or "
                "TCGA, so it was set to Biopsy."
            )
            settings_df.at[idx, "Segmentation Config"] = "Biopsy"

    return settings_df, warnings


# Per-slide fields that must agree for slides aggregated into one sample:
# a sample is analysed once, with the first slide's values.
SAMPLE_LEVEL_FIELDS = ("Sex", "Site Type", "Tissue Site", "Cancer Subtype")


def sample_metadata_conflicts(rows) -> list[str]:
    """Describe sample-level fields that differ across a sample's slides.

    Args:
        rows: The settings rows (dict-like) of the slides in one sample.

    Returns:
        One message per conflicting field; empty if all rows agree.
    """
    rows = list(rows)
    if len(rows) < 2:
        return []
    conflicts = []
    for field in SAMPLE_LEVEL_FIELDS:
        values = [str(row.get(field, "") or "") for row in rows]
        if len(set(values)) > 1:
            conflicts.append(
                f"{field} differs across the sample's slides "
                f"({', '.join(sorted(set(values)))}); using '{values[0]}' "
                "from the first slide"
            )
    return conflicts


def default_sample_ids(slide_names: list[str]) -> list[str]:
    """One Sample ID per slide: the file stem, made unique.

    Slides sharing a Sample ID are analyzed as one sample, so two different
    slides that merely share a file name (slide.svs from two folders) must
    not get the same default ID. Users group slides on purpose by setting
    the Sample ID themselves.
    """
    seen: dict[str, int] = {}
    ids = []
    for name in slide_names:
        stem = Path(str(name)).stem
        seen[stem] = seen.get(stem, 0) + 1
        ids.append(stem if seen[stem] == 1 else f"{stem}_{seen[stem]}")
    return ids


def fill_blank_sample_ids(settings_df: pd.DataFrame) -> pd.DataFrame:
    """Give every slide with a blank Sample ID one of its own.

    Blank means empty, NaN or None (or their ``str()`` forms). The default is
    the file stem, suffixed ``_2``, ``_3`` ... when that ID is already in use,
    so a blank never groups two slides, nor a slide with a sample the user
    named. Slides are grouped only by Sample IDs the user set.
    """
    settings_df = settings_df.copy()
    if "Sample ID" not in settings_df.columns:
        settings_df["Sample ID"] = ""
    ids = settings_df["Sample ID"]
    text = ids.astype(str).str.strip()
    blank = ids.isna() | text.isin(["", "nan", "NaN", "None", "<NA>"])
    taken = set(text[~blank])
    filled = []
    for slide in settings_df.loc[blank, "Slide"]:
        stem = Path(str(slide)).stem
        candidate, n = stem, 1
        while candidate in taken:
            n += 1
            candidate = f"{stem}_{n}"
        taken.add(candidate)
        filled.append(candidate)
    settings_df["Sample ID"] = settings_df["Sample ID"].astype(object)
    settings_df.loc[blank, "Sample ID"] = filled
    return settings_df


def keep_settings_for_slides(
    previous: pd.DataFrame | None, current: pd.DataFrame
) -> pd.DataFrame:
    """Settings for a changed list of slides: slides that were already listed
    keep their row from ``previous`` (per-slide values and Sample ID); new
    slides keep their row from ``current``, with a Sample ID that doesn't
    collide with the kept ones. Same-named slides are matched in order (new
    ones are appended); if one of several same-named slides was removed, those
    slides all get their ``current`` rows, since the names can't tell which
    remained.
    """
    if previous is None or len(previous) == 0 or "Slide" not in previous:
        return current
    from collections import Counter, defaultdict, deque

    before = Counter(str(s) for s in previous["Slide"])
    now = Counter(str(s) for s in current["Slide"])
    earlier = defaultdict(deque)
    for _, row in previous.iterrows():
        name = str(row["Slide"])
        # One of several same-named slides was removed: which rows belong to
        # the ones left can't be told from the names, so don't guess.
        if not (before[name] > 1 and now[name] < before[name]):
            earlier[name].append(row)
    rows, new = [], []
    for i, row in current.reset_index(drop=True).iterrows():
        kept = earlier[str(row["Slide"])]
        if kept:
            rows.append(kept.popleft().reindex(current.columns))
        else:
            row = row.copy()
            if "Sample ID" in row:
                row["Sample ID"] = ""
            rows.append(row)
            new.append(i)
    merged = pd.DataFrame(rows, columns=current.columns).reset_index(drop=True)
    return fill_blank_sample_ids(merged) if new and "Sample ID" in merged else merged
