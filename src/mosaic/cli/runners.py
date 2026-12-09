"""CLI execution routines for single-slide and batch slide processing.

Each mode has two steps:

1. ``prepare_*``: check every input (paths, slides, settings values, output
   directory) and return the settings to run. Problems raise
   :class:`~mosaic.cli.validation.CliInputError`, before any model is loaded.
2. ``run_*``: analyse. A batch writes each sample's results as soon as it
   finishes and carries on after a failed sample.
"""

import contextlib
import os
import re
import signal
import threading
from argparse import Namespace
from pathlib import Path

import pandas as pd
from loguru import logger

from mosaic.settings import (
    SETTINGS_COLUMNS,
    SEX_OPTIONS,
    get_tissue_sites,
    load_settings,
    normalize_settings,
    sample_metadata_conflicts,
)
from mosaic.analysis import (
    analyze_slide,
    extract_slide_features,
    run_inference_from_features,
)
from mosaic.build_info import get_provenance
from mosaic.cli import validation
from mosaic.cli.validation import CliInputError
from mosaic.hardware import DEFAULT_NUM_WORKERS
from mosaic.model_manager import load_all_models
from mosaic.ui.utils import get_oncotree_code_name

# The column naming what each result row belongs to; the web UI uses the same
# name. It holds the Sample ID (the slide name unless slides were grouped).
SAMPLE_COLUMN = "Slide"


def _write_run_metadata(output_dir: Path, args: Namespace, inputs: dict) -> None:
    """Write run_metadata.json: code/model provenance plus the run's inputs, so
    every output in this directory can be traced to what produced it."""
    import json

    metadata = {
        "provenance": get_provenance(
            paladin_weights=getattr(args, "paladin_weights", None)
        ),
        "inputs": inputs,
        "created": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    path = output_dir / "run_metadata.json"
    try:
        path.write_text(json.dumps(metadata, indent=2, default=str))
        logger.info(f"Saved run metadata to {path}")
    except OSError as e:
        logger.warning(f"Could not write run metadata to {path}: {e}")


def _run_inputs(args: Namespace) -> dict:
    keys = (
        "slide_path",
        "slide_csv",
        "site_type",
        "sex",
        "tissue_site",
        "cancer_subtype",
        "ihc_subtype",
        "segmentation_config",
        "paladin_weights",
    )
    return {k: getattr(args, k, None) for k in keys}


def _num_workers(args: Namespace) -> int:
    workers = getattr(args, "num_workers", None)
    return DEFAULT_NUM_WORKERS if workers is None else workers


def _warn_failed_biomarkers(paladin_results: pd.DataFrame, sample: str = "") -> None:
    """Failed Paladin models are kept as rows with a blank probability."""
    failed = paladin_results["Prob. Present"].isna()
    if failed.any():
        names = ", ".join(paladin_results.loc[failed, "Biomarker"])
        where = f" for {sample}" if sample else ""
        logger.warning(
            f"{int(failed.sum())} Paladin biomarker model(s) failed{where} "
            f"(blank probability in the CSV): {names}"
        )


def _aeon_ran(cancer_subtype) -> bool:
    """Aeon runs only when the cancer subtype is not given."""
    return cancer_subtype in ("Unknown", None, "")


def _safe_name(name: str) -> str:
    """A Sample ID usable as part of a file name."""
    return re.sub(r"[\\/:*?\"<>|\s]+", "_", str(name)).strip("._") or "sample"


def _subtype_names(codes) -> list:
    return [f"{get_oncotree_code_name(code)} ({code})" for code in codes]


def _aeon_table(aeon_results: pd.DataFrame) -> pd.DataFrame:
    """Aeon results as columns Cancer Subtype (name) and Confidence."""
    if "Cancer Subtype" in aeon_results.columns:
        aeon_results = aeon_results.set_index("Cancer Subtype")
    table = aeon_results.rename_axis("Cancer Subtype").reset_index()
    table["Cancer Subtype"] = _subtype_names(table["Cancer Subtype"])
    return table


def _paladin_table(paladin_results: pd.DataFrame, sample_id: str) -> pd.DataFrame:
    """Paladin results labelled with their sample, subtypes as names."""
    table = paladin_results.copy()
    if SAMPLE_COLUMN in table.columns:
        table = table.drop(columns=[SAMPLE_COLUMN])
    table.insert(0, SAMPLE_COLUMN, sample_id)
    table["Cancer Subtype"] = _subtype_names(table["Cancer Subtype"])
    return table


def _warn_overwrites(output_dir: Path, names: list[str], remove=()) -> None:
    """Warn about files this run replaces; delete ``remove`` (outputs of an
    earlier run that this run may not rewrite, which would otherwise look
    current next to the new results)."""
    existing = [n for n in [*names, *remove] if (output_dir / n).exists()]
    if existing:
        shown = ", ".join(existing[:5]) + (
            f" and {len(existing) - 5} more" if len(existing) > 5 else ""
        )
        logger.warning(
            f"Replacing {len(existing)} existing file(s) in {output_dir}: {shown}"
        )
    for name in remove:
        (output_dir / name).unlink(missing_ok=True)


ERROR_LOG = "failed_samples.log"


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    """Write a CSV via a temporary file, so an interrupted write can't leave
    a truncated file that looks complete."""
    part = path.with_name(path.name + ".part")
    table.to_csv(part, index=False)
    os.replace(part, path)


def _write_png(image, path: Path) -> None:
    part = path.with_name(path.name + ".part")
    image.save(part, format="PNG")
    os.replace(part, path)


@contextlib.contextmanager
def _deferred_interrupt():
    """Hold off Ctrl-C while results are written or models are released,
    then honour it. Only the main thread can handle signals."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    received = []
    previous = signal.signal(signal.SIGINT, lambda *_: received.append(True))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if received:
        raise KeyboardInterrupt


def _log_failure(path: Path, sample_id: str, error: BaseException) -> None:
    """Append the full traceback, so a batch run's failure can be diagnosed
    without rerunning it with --debug."""
    import traceback

    with open(path, "a", encoding="utf-8") as f:
        f.write(f"=== {sample_id}\n")
        f.write("".join(traceback.format_exception(error)))
        f.write("\n")


def _free_memory_after_failure(model_cache) -> None:
    """A failed sample (e.g. CUDA out of memory) may leave tensors or a
    half-loaded Paladin model behind; release them before the next sample."""
    import gc

    import torch

    from mosaic.health import release_memory

    cleanup_paladin = getattr(model_cache, "cleanup_paladin", None)
    if callable(cleanup_paladin):
        cleanup_paladin()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    release_memory()


def _check_settings(
    settings_df: pd.DataFrame,
    cancer_subtype_name_map: dict,
    cancer_subtypes: list,
    reversed_cancer_subtype_name_map: dict,
    scope: str,
) -> pd.DataFrame:
    """Canonical settings, or CliInputError listing every problem."""
    settings_df, problems = validation.canonicalize_settings(
        settings_df, cancer_subtype_name_map, get_tissue_sites(), SEX_OPTIONS
    )
    # Before normalize_settings, which would turn a rejected subtype into
    # Unknown and add a misleading "Sex is required".
    problems += validation.sex_problems(settings_df, scope=scope)
    # Canonical values pass unchanged; kept for anything it still corrects.
    settings_df, warnings = normalize_settings(
        settings_df,
        cancer_subtype_name_map,
        cancer_subtypes,
        reversed_cancer_subtype_name_map,
    )
    for warning in warnings:
        logger.warning(warning)
    problems += validation.check_paths(settings_df)
    if problems:
        what = "the slide" if scope == "single" else "the settings CSV"
        raise CliInputError(validation.format_problems(problems, what))
    return settings_df


def _check_output_dir(args: Namespace) -> Path:
    problem = validation.output_dir_problem(args.output_dir)
    if problem:
        raise CliInputError(problem)
    return Path(args.output_dir)


# ---------------------------------------------------------------------------
# Single slide
# ---------------------------------------------------------------------------


def prepare_single(
    args: Namespace,
    cancer_subtype_name_map: dict,
    cancer_subtypes: list,
    reversed_cancer_subtype_name_map: dict,
) -> pd.DataFrame:
    """Check a --slide-path run; return its one-row settings.

    Raises:
        CliInputError: For a missing output directory, an unusable slide, an
            unrecognised setting, or a missing --sex when Aeon must run.
    """
    _check_output_dir(args)
    settings_df = pd.DataFrame(
        [
            [
                args.slide_path,
                args.site_type,
                args.sex,
                args.tissue_site,
                args.cancer_subtype,
                args.segmentation_config,
                Path(args.slide_path).stem,
            ]
        ],
        columns=SETTINGS_COLUMNS,
    )
    return _check_settings(
        settings_df,
        cancer_subtype_name_map,
        cancer_subtypes,
        reversed_cancer_subtype_name_map,
        scope="single",
    )


def run_single_slide(
    args: Namespace,
    cancer_subtype_name_map: dict,
    cancer_subtypes: list,
    reversed_cancer_subtype_name_map: dict,
    settings: pd.DataFrame | None = None,
) -> bool:
    """Analyse the slide given with --slide-path.

    Args:
        args: Parsed CLI arguments.
        cancer_subtype_name_map: Mapping from display name to OncoTree code.
        cancer_subtypes: List of valid OncoTree codes.
        reversed_cancer_subtype_name_map: Mapping from OncoTree code to display name.
        settings: Output of :func:`prepare_single`; checked here if omitted.

    Returns:
        False if no tissue was found (nothing written), else True.

    Raises:
        CliInputError: As :func:`prepare_single`.
    """
    if settings is None:
        settings = prepare_single(
            args,
            cancer_subtype_name_map,
            cancer_subtypes,
            reversed_cancer_subtype_name_map,
        )
    row = settings.iloc[0]
    output_dir = Path(args.output_dir)
    slide_name = Path(args.slide_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = ["run_metadata.json", f"{slide_name}_mask.png"]
    if _aeon_ran(row["Cancer Subtype"]):
        expected.append(f"{slide_name}_aeon_results.csv")
    _warn_overwrites(output_dir, expected + [f"{slide_name}_paladin_results.csv"])
    _write_run_metadata(output_dir, args, _run_inputs(args))

    slide_mask, aeon_results, paladin_results = analyze_slide(
        args.slide_path,
        row["Segmentation Config"],
        row["Site Type"],
        row["Sex"],
        row["Tissue Site"],
        row["Cancer Subtype"],
        cancer_subtype_name_map,
        args.ihc_subtype,
        num_workers=_num_workers(args),
        paladin_weights=args.paladin_weights,
    )
    if slide_mask is None and aeon_results is None and paladin_results is None:
        logger.error(
            f"No tissue found in {args.slide_path}; no results were written "
            "(check the slide, or try another --segmentation-config)"
        )
        # it describes outputs that don't exist
        (output_dir / "run_metadata.json").unlink(missing_ok=True)
        return False

    if slide_mask is not None:
        mask_path = output_dir / f"{slide_name}_mask.png"
        _write_png(slide_mask, mask_path)
        logger.info(f"Saved slide mask to {mask_path}")
    if aeon_results is not None and _aeon_ran(row["Cancer Subtype"]):
        aeon_output_path = output_dir / f"{slide_name}_aeon_results.csv"
        _write_csv(_aeon_table(aeon_results), aeon_output_path)
        logger.info(f"Saved Aeon results to {aeon_output_path}")
    elif not _aeon_ran(row["Cancer Subtype"]):
        logger.info(
            f"Aeon not run: cancer subtype given ({row['Cancer Subtype']}); "
            "no Aeon results file"
        )
    if paladin_results is not None and len(paladin_results) > 0:
        paladin_output_path = output_dir / f"{slide_name}_paladin_results.csv"
        _write_csv(_paladin_table(paladin_results, slide_name), paladin_output_path)
        logger.info(f"Saved Paladin results to {paladin_output_path}")
        _warn_failed_biomarkers(paladin_results)
    else:
        logger.warning(f"No Paladin biomarker results for {slide_name}")
    return True


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------


def prepare_batch(
    args: Namespace,
    cancer_subtype_name_map: dict,
    cancer_subtypes: list,
    reversed_cancer_subtype_name_map: dict,
) -> pd.DataFrame:
    """Check a --slide-csv run; return its settings with resolved slide paths.

    Raises:
        CliInputError: For a missing output directory, an unreadable or empty
            CSV, or (all listed at once) unusable slides, unrecognised settings
            values, or a missing Sex where Aeon must run.
    """
    _check_output_dir(args)
    settings_df = validation.read_settings_csv(args.slide_csv, loader=load_settings)
    settings_df["Slide"] = [
        str(validation.resolve_csv_slide_path(slide, args.slide_csv))
        for slide in settings_df["Slide"]
    ]
    settings_df = _check_settings(
        settings_df,
        cancer_subtype_name_map,
        cancer_subtypes,
        reversed_cancer_subtype_name_map,
        scope="batch",
    )
    by_file_name: dict = {}
    for sid in _sample_groups(settings_df):
        by_file_name.setdefault(_safe_name(sid), []).append(sid)
    clashes = [ids for ids in by_file_name.values() if len(ids) > 1]
    if clashes:
        raise CliInputError(
            "Sample IDs would share output file names: "
            + "; ".join(" and ".join(repr(i) for i in ids) for ids in clashes)
            + ". Make them differ in more than spaces or punctuation."
        )
    return settings_df


def _sample_groups(settings_df: pd.DataFrame) -> dict:
    """Sample ID → [(row index, slide path, row)], in CSV order."""
    groups: dict = {}
    for idx in range(len(settings_df)):
        row = settings_df.iloc[idx]
        value = row.get("Sample ID", "")
        # numeric IDs arrive as ints: 0 is an ID, not a blank
        sid = Path(str(row["Slide"])).stem if validation.is_blank(value) else str(value)
        groups.setdefault(sid, []).append((idx, row["Slide"], row))
    return groups


def _mask_name(idx: int, slide) -> str:
    return f"{idx:03d}_{Path(str(slide)).stem}_mask.png"


def run_batch(
    args: Namespace,
    cancer_subtype_name_map: dict,
    cancer_subtypes: list,
    reversed_cancer_subtype_name_map: dict,
    settings: pd.DataFrame | None = None,
) -> bool:
    """Analyse the slides listed in --slide-csv.

    Models are loaded once for the whole batch. Rows sharing a Sample ID are
    aggregated into one sample. Each sample's files are written when it
    finishes; a sample that fails is reported and the rest still run.

    Args:
        args: Parsed CLI arguments.
        cancer_subtype_name_map: Mapping from display name to OncoTree code.
        cancer_subtypes: List of valid OncoTree codes.
        reversed_cancer_subtype_name_map: Mapping from OncoTree code to display name.
        settings: Output of :func:`prepare_batch`; checked here if omitted.

    Returns:
        True if every sample succeeded.

    Raises:
        CliInputError: As :func:`prepare_batch`.
    """
    if settings is None:
        settings = prepare_batch(
            args,
            cancer_subtype_name_map,
            cancer_subtypes,
            reversed_cancer_subtype_name_map,
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = _sample_groups(settings)
    is_multi_slide = any(len(v) > 1 for v in groups.values())
    logger.info(
        f"Processing {len(settings)} slides → {len(groups)} samples"
        f"{' (multi-slide mode)' if is_multi_slide else ''}"
    )
    # Results of an earlier run into this folder are removed up front: a
    # sample that now fails, or no longer runs Aeon, would otherwise leave its
    # old files looking like this run's.
    previous = ["combined_aeon_results.csv", "combined_paladin_results.csv"]
    previous += [ERROR_LOG]
    for sid, slide_list in groups.items():
        previous += [
            f"{_safe_name(sid)}_{kind}_results.csv" for kind in ("paladin", "aeon")
        ]
        previous += [_mask_name(idx, slide) for idx, slide, _ in slide_list]
    _warn_overwrites(output_dir, ["run_metadata.json"], remove=previous)
    _write_run_metadata(output_dir, args, _run_inputs(args))

    model_cache = load_all_models(use_gpu=True, aggressive_memory_mgmt=None)

    aeon_tables = []  # (sample_id, table)
    paladin_tables = []
    failures = []  # (sample_id, reason)
    finished = 0
    interrupted = False
    try:
        for n, (sample_id, slide_list) in enumerate(groups.items(), start=1):
            logger.info(f"Sample {n}/{len(groups)}: {sample_id}")
            try:
                if len(slide_list) == 1:
                    masks, aeon_results, paladin_results = _analyze_one_slide(
                        slide_list, args, cancer_subtype_name_map, model_cache
                    )
                else:
                    masks, aeon_results, paladin_results = _analyze_grouped_sample(
                        sample_id,
                        slide_list,
                        args,
                        cancer_subtype_name_map,
                        model_cache,
                    )
            except Exception as e:  # pylint: disable=broad-except
                reason = str(e).splitlines()[0] if str(e) else type(e).__name__
                if getattr(args, "debug", False):
                    logger.opt(exception=e).error(f"[{sample_id}] failed")
                logger.error(f"[{sample_id}] failed: {reason} (details in {ERROR_LOG})")
                _log_failure(output_dir / ERROR_LOG, sample_id, e)
                failures.append((sample_id, reason))
                _free_memory_after_failure(model_cache)
                continue
            # a Ctrl-C now waits until this sample's files are complete
            with _deferred_interrupt():
                aeon_table, paladin_table = _save_sample_outputs(
                    output_dir,
                    sample_id,
                    slide_list[0][2]["Cancer Subtype"],
                    masks,
                    aeon_results,
                    paladin_results,
                )
                if aeon_table is not None:
                    aeon_tables.append((sample_id, aeon_table))
                if paladin_table is not None:
                    paladin_tables.append(paladin_table)
                finished += 1
    except KeyboardInterrupt:
        # Ctrl-C: keep what finished, including the combined files.
        interrupted = True
    finally:
        try:
            # a second Ctrl-C must not skip these or truncate a file
            with _deferred_interrupt():
                logger.info("Cleaning up model cache")
                model_cache.cleanup()
                _save_combined_outputs(output_dir, aeon_tables, paladin_tables)
        except KeyboardInterrupt:
            interrupted = True

    if interrupted:
        logger.error(
            f"Interrupted after {finished}/{len(groups)} samples; their files "
            "and the combined files are in the output directory"
        )
        raise KeyboardInterrupt

    succeeded = len(groups) - len(failures)
    if failures:
        details = "; ".join(f"{sid} ({reason})" for sid, reason in failures)
        logger.error(
            f"Batch finished: {succeeded}/{len(groups)} samples succeeded. "
            f"Failed: {details}"
        )
        return False
    logger.success(f"Batch finished: all {len(groups)} samples succeeded")
    return True


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _analyze_one_slide(slide_list, args, cancer_subtype_name_map, model_cache):
    idx, slide_path, row = slide_list[0]
    slide_mask, aeon_results, paladin_results = analyze_slide(
        slide_path=slide_path,
        seg_config=row["Segmentation Config"],
        site_type=row["Site Type"],
        sex=row["Sex"],
        tissue_site=row.get("Tissue Site", "Unknown"),
        cancer_subtype=row["Cancer Subtype"],
        cancer_subtype_name_map=cancer_subtype_name_map,
        ihc_subtype=row.get("IHC Subtype", ""),
        num_workers=_num_workers(args),
        progress=lambda frac=None, desc=None: None,
        request=None,
        model_cache=model_cache,
        paladin_weights=args.paladin_weights,
    )
    if slide_mask is None and aeon_results is None and paladin_results is None:
        # analyze_slide returns nothing when segmentation finds no tissue;
        # without this the sample wrote nothing yet counted as a success.
        raise ValueError(f"no tissue found in {Path(str(slide_path)).name}")
    masks = [] if slide_mask is None else [(slide_mask, _mask_name(idx, slide_path))]
    return masks, aeon_results, paladin_results


def _analyze_grouped_sample(
    sample_id, slide_list, args, cancer_subtype_name_map, model_cache
):
    from mussel.utils.feature_extract import aggregate_sample_features
    from mosaic.inference.data import encode_sex, encode_tissue_site

    logger.info(f"[{sample_id}] {len(slide_list)} slides — aggregating")

    per_slide_features = []
    per_slide_coords = []
    per_sample_ids = []
    masks = []

    for sub_idx, (idx, slide_path, row) in enumerate(slide_list):
        slide_name = Path(str(row["Slide"])).name
        logger.info(f"  [{sub_idx + 1}/{len(slide_list)}] Extracting: {slide_name}")

        slide_mask, features, coords = extract_slide_features(
            slide_path=slide_path,
            seg_config=row["Segmentation Config"],
            num_workers=_num_workers(args),
            progress=lambda frac=None, desc=None: None,
            model_cache=model_cache,
        )

        if features is None:
            logger.warning(
                f"[{sample_id}] no tissue found in {slide_name}; left out of the sample"
            )
            continue

        per_slide_features.append(features)
        per_slide_coords.append(coords)
        per_sample_ids.append(sample_id)
        if slide_mask is not None:
            masks.append((slide_mask, _mask_name(idx, slide_path)))

    if not per_slide_features:
        raise ValueError("no tissue found in any of the sample's slides")

    agg_dict = aggregate_sample_features(
        per_slide_features, per_slide_coords, per_sample_ids
    )
    agg_features, _ = agg_dict[sample_id]
    logger.info(f"  Aggregated: {agg_features.shape[0]} tiles")

    first_row = slide_list[0][2]
    for conflict in sample_metadata_conflicts(row for _, _, row in slide_list):
        logger.warning(f"[{sample_id}] {conflict}")
    sex_idx_val = encode_sex(first_row["Sex"]) if first_row.get("Sex") else None
    ts_idx_val = encode_tissue_site(first_row.get("Tissue Site", "Unknown"))

    aeon_results, paladin_results = run_inference_from_features(
        features=agg_features,
        site_type=first_row["Site Type"],
        sex_idx=sex_idx_val,
        tissue_site_idx=ts_idx_val,
        cancer_subtype=first_row["Cancer Subtype"],
        cancer_subtype_name_map=cancer_subtype_name_map,
        model_cache=model_cache,
        num_workers=_num_workers(args),
        progress=lambda frac=None, desc=None: None,
        paladin_weights=args.paladin_weights,
    )
    return masks, aeon_results, paladin_results


def _save_sample_outputs(
    output_dir, sample_id, cancer_subtype, masks, aeon_results, paladin_results
):
    """Write one sample's files now; return its Aeon and Paladin tables."""
    name = _safe_name(sample_id)
    for slide_mask, mask_name in masks:
        mask_path = output_dir / mask_name
        _write_png(slide_mask, mask_path)
        logger.info(f"Saved slide mask to {mask_path}")

    aeon_table = None
    if aeon_results is not None and _aeon_ran(cancer_subtype):
        aeon_table = _aeon_table(aeon_results)
        aeon_path = output_dir / f"{name}_aeon_results.csv"
        _write_csv(aeon_table, aeon_path)
        logger.info(f"Saved Aeon results to {aeon_path}")
    elif not _aeon_ran(cancer_subtype):
        logger.info(
            f"[{sample_id}] Aeon not run: cancer subtype given ({cancer_subtype})"
        )

    paladin_table = None
    if paladin_results is not None and len(paladin_results) > 0:
        paladin_table = _paladin_table(paladin_results, sample_id)
        paladin_path = output_dir / f"{name}_paladin_results.csv"
        _write_csv(paladin_table, paladin_path)
        logger.info(f"Saved Paladin results to {paladin_path}")
        _warn_failed_biomarkers(paladin_table, sample_id)
    else:
        logger.warning(f"[{sample_id}] no Paladin biomarker results")
    return aeon_table, paladin_table


def _save_combined_outputs(output_dir, aeon_tables, paladin_tables):
    """combined_aeon_results.csv (one confidence column per sample, named by
    its Sample ID) and combined_paladin_results.csv."""
    if aeon_tables:
        combined = None
        for sample_id, table in aeon_tables:
            column = table.set_index("Cancer Subtype")["Confidence"].rename(sample_id)
            combined = (
                column.to_frame()
                if combined is None
                else combined.join(column, how="outer")
            )
        path = output_dir / "combined_aeon_results.csv"
        _write_csv(combined.reset_index(), path)
        logger.info(f"Saved combined Aeon results to {path}")

    if paladin_tables:
        path = output_dir / "combined_paladin_results.csv"
        _write_csv(pd.concat(paladin_tables, ignore_index=True), path)
        logger.info(f"Saved combined Paladin results to {path}")
