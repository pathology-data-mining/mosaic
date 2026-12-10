"""Analysis pipeline for Mosaic slide processing.

This module owns the global model/subtype state and the ``analyze_slides``
generator function that drives the Gradio event loop.  It is intentionally
separate from ``app.py`` so that the business-logic can be imported and tested
without loading the entire Gradio UI.

Public surface (re-exported by ``mosaic.ui.app`` for backward compatibility):
- ``analyze_slides`` — main generator used by the Gradio ``analyze_button``
- ``set_cancer_subtype_maps`` — called by ``gradio_app.py`` after model download
- ``cancer_subtype_name_map`` — module-level dict (read by ``launch_gradio``)
"""

import os
from collections import Counter, defaultdict, deque
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import gradio as gr
import pandas as pd
from loguru import logger
from mussel.utils.feature_extract import aggregate_sample_features
from PIL import Image

from mosaic.ui.utils import (
    get_oncotree_code_name,
    create_user_directory,
    validate_settings,
    SETTINGS_COLUMNS,
)
from mosaic.analysis import (
    analyze_slide,
    extract_slide_features,
    run_inference_from_features,
)
from mosaic.data_directory import get_tcga_cache_directory
from mosaic.build_info import format_provenance, get_provenance
from mosaic.slide_validation import slide_read_error
from mosaic.maintenance import touch_dirs
from mosaic import health
from mosaic.gpu_queue import GpuBusyError, format_wait, gpu_queue
from mosaic import run_control
from mosaic.run_control import AnalysisStopped, RunControl
from mosaic.settings import (
    DEFAULT_PALADIN_WEIGHTS,
    default_sample_ids,
    fill_blank_sample_ids,
    sample_metadata_conflicts,
)


def align_settings_to_slides(settings: pd.DataFrame, slide_names: list) -> pd.DataFrame:
    """Order settings rows to match the slides, by the "Slide" column.

    Rows used to be paired with slides by position, so a settings CSV listing
    slides in another order, or naming a slide that wasn't uploaded, silently
    applied one slide's settings to another.
    """
    if len(slide_names) <= 1:
        return settings  # single slide: settings come from the dropdowns
    listed = [str(n) for n in settings["Slide"]]
    want, have = Counter(slide_names), Counter(listed)
    if want != have:
        problems = []
        missing = sorted(n for n in want if have[n] < want[n])
        extra = sorted(n for n in have if want[n] < have[n] and n not in want)
        miscounted = sorted(n for n in have if n in want and have[n] > want[n])
        if missing:
            problems.append(f"no settings row for {', '.join(missing)}")
        if extra:
            problems.append(
                f"settings for slides that weren't uploaded: {', '.join(extra)}"
            )
        if miscounted:
            problems.append(f"too many rows for {', '.join(miscounted)}")
        raise gr.Error(
            "The settings don't match the uploaded slides: "
            + "; ".join(problems)
            + ". The Slide column must list each uploaded file once."
        )
    # Same-named slides (e.g. two uploads called slide.svs) pair in order.
    positions = defaultdict(deque)
    for i, name in enumerate(listed):
        positions[name].append(i)
    order = [positions[name].popleft() for name in slide_names]
    return settings.iloc[order].reset_index(drop=True)


def _slide_path(slide) -> str:
    """Filesystem path of a slide input.

    TCGA slides arrive as Path objects, whose .name is only the filename;
    uploads arrive as str paths or file objects whose .name is the path.
    """
    if isinstance(slide, (str, os.PathLike)):
        return str(slide)
    return slide.name


AEON_NOTE = "> **Confidence (0–1):** Higher = more likely the correct diagnosis."
PALADIN_COLUMNS = ["Slide", "Cancer Subtype", "Biomarker", "Prob. Present", "Weights"]


def empty_paladin_table() -> pd.DataFrame:
    """An empty Paladin table with its columns, for clearing results."""
    return pd.DataFrame(columns=PALADIN_COLUMNS)


PALADIN_NOTE = (
    "> **Prob. Present (0–1):** Probability a genomic alteration is present. "
    "Near 1.0 = likely present, near 0.0 = likely absent. "
    "**Weights:** which Paladin models produced each prediction."
)
from mosaic.model_manager import load_all_models
from mosaic.hardware import IS_HF_SPACES, IS_T4_GPU, GPU_TYPE, DEFAULT_NUM_WORKERS
from mosaic.telemetry import extract_user_info
from mosaic.tcga import (
    compute_settings_hash,
    load_analysis_results,
    save_analysis_results,
    upload_results_to_hf,
)


_GALLERY_MAX_SIZE = 512

# Save masks directly into Gradio's cache directory so that Gradio skips its
# hash-and-copy step in move_files_to_cache (which reads the entire file from
# disk to SHA-256 it, then copies it — expensive on network filesystems).
_GRADIO_CACHE_DIR = Path(
    os.environ.get("GRADIO_TEMP_DIR") or (Path(tempfile.gettempdir()) / "gradio")
)


def _settings_record(row, paladin_weights) -> dict:
    """The settings saved with a result in My Results."""
    return {
        "seg_config": row["Segmentation Config"],
        "site_type": row["Site Type"],
        "sex": row["Sex"],
        "tissue_site": row.get("Tissue Site", "Unknown"),
        "cancer_subtype": row["Cancer Subtype"],
        "paladin_weights": paladin_weights,
    }


def _save_to_my_results(user_info, **result) -> None:
    """Save a result to My Results: signed-in users on HF Spaces, everyone
    locally. Best effort; a failure never fails the analysis."""
    if IS_HF_SPACES:
        if not (user_info.is_logged_in and user_info.username):
            return
        username = user_info.username
    else:
        from mosaic.ui.user_tabs import LOCAL_DEBUG_USERNAME

        username = LOCAL_DEBUG_USERNAME
    try:
        from mosaic.user_results import save_analysis_results as save_user_results

        save_user_results(username=username, **result)
    except Exception as e:  # pylint: disable=broad-except
        logger.warning(f"Failed to save user results (non-fatal): {e}")


def _no_biomarker_note(sample_id, aeon_results, paladin_results, subtype_given):
    """Explain a sample without biomarker predictions, or None if it has some.

    Paladin has models for about 40 cancer subtypes while Aeon predicts over
    100, so a sample whose subtype has no models gets no Paladin rows at all.
    Aeon's table holds the subtype Paladin used (a given subtype at 1.0).
    """
    if paladin_results is not None and len(paladin_results) > 0:
        return None
    if aeon_results is None or len(aeon_results) == 0:
        return None  # nothing was analyzed (e.g. no tissue); reported elsewhere
    code = str(aeon_results.index[0])
    source = "the cancer subtype given" if subtype_given else "Aeon's top prediction"
    return (
        f"> **No biomarker predictions for {sample_id}:** Paladin has no models "
        f"for {get_oncotree_code_name(code)} ({code}), {source}. If the slide "
        "is another subtype, set Cancer Subtype to run that subtype's biomarkers."
    )


def _save_mask_as_png(mask_image, name):
    """Downsample and save a PIL mask image as PNG for the browser Gallery.

    Images are downsampled to _GALLERY_MAX_SIZE to match the Gallery's rendered
    thumbnail size (3 columns ~ 250px each).

    Files are saved into Gradio's cache directory to avoid the hash-and-copy
    overhead in Gradio's postprocessing pipeline.

    Args:
        mask_image: PIL Image object to save
        name: Filename for the saved image

    Returns:
        Path to the saved PNG file, or None if mask_image is invalid
    """
    if not isinstance(mask_image, Image.Image):
        return None
    w, h = mask_image.size
    if w > _GALLERY_MAX_SIZE or h > _GALLERY_MAX_SIZE:
        scale = _GALLERY_MAX_SIZE / max(w, h)
        mask_image = mask_image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    cache_subdir = _GRADIO_CACHE_DIR / "mosaic_masks"
    cache_subdir.mkdir(parents=True, exist_ok=True)
    path = cache_subdir / name
    mask_image.save(path, format="PNG")
    return str(path)


# Global variables for cancer subtypes (set by download_and_process_models)
cancer_subtype_name_map = {}
reversed_cancer_subtype_name_map = {}
cancer_subtypes = []

# Global model cache for T4 (to persist models across sequential requests)
_global_model_cache = None

# Background download thread for model initialization
_model_download_thread = None
_core_models_complete = False  # Track core models separately
_shutdown_requested = False  # Flag to signal graceful shutdown


def set_cancer_subtype_maps(csn_map, rcsn_map, cs):
    """Set the global cancer subtype maps."""
    global cancer_subtype_name_map, reversed_cancer_subtype_name_map, cancer_subtypes
    cancer_subtype_name_map = csn_map
    reversed_cancer_subtype_name_map = rcsn_map
    cancer_subtypes = cs


def request_shutdown():
    """Signal the background model download thread to stop gracefully."""
    global _shutdown_requested
    _shutdown_requested = True


def is_shutdown_requested() -> bool:
    """Return True if a shutdown has been requested."""
    return _shutdown_requested


def start_background_model_download():
    """Start downloading all models in a background thread.

    Downloads core models (CTransPath, Optimus, Aeon) and Paladin models asynchronously.
    This allows Gradio to start immediately and satisfy HF Spaces health checks.
    """
    global _model_download_thread, _core_models_complete

    if _model_download_thread is not None:
        logger.info("Background model download already started, skipping")
        return

    def download_worker():
        global _core_models_complete, _shutdown_requested
        try:
            from mosaic.model_download import (
                download_core_models,
                download_paladin_models,
            )

            logger.info("🔄 Starting background download of all models...")

            # Check for shutdown before starting
            if _shutdown_requested:
                logger.info("Shutdown requested, aborting model download")
                return

            download_core_models()
            _core_models_complete = True
            logger.info("✅ Core models downloaded (analysis can proceed)")

            # Check for shutdown before Paladin download
            if _shutdown_requested:
                logger.info("Shutdown requested, skipping Paladin model download")
                return

            download_paladin_models()
            logger.info("✅ All model downloads complete")
        except RuntimeError as e:
            if "interpreter shutdown" in str(e) or "cannot schedule new futures" in str(
                e
            ):
                logger.info(
                    "Interpreter shutting down, stopping model download gracefully"
                )
            else:
                logger.exception(f"❌ Error during background model download: {e}")
            _core_models_complete = True  # Unblock pipeline even on error
        except Exception as e:
            logger.exception(f"❌ Error during background model download: {e}")
            _core_models_complete = True  # Unblock pipeline even on error

    import threading

    _model_download_thread = threading.Thread(target=download_worker, daemon=True)
    _model_download_thread.start()
    logger.info("🚀 Model download started in background thread")


def analyze_slides(
    slides,
    settings_input,
    site_type,
    sex,
    tissue_site,
    cancer_subtype,
    ihc_subtype,
    seg_config,
    user_dir,
    slide_ids=None,  # Mapping from filename to slide_id
    session_id: str = "",
    paladin_weights: str = DEFAULT_PALADIN_WEIGHTS,
    progress=gr.Progress(track_tqdm=True),
    request: gr.Request = None,
    profile: Optional[gr.OAuthProfile] = None,
):
    global _model_download_thread, _core_models_complete

    # Code/model versions behind this run; saved with results and shown in UI.
    run_provenance = get_provenance(paladin_weights=paladin_weights)

    def _truncate_name(name: str, max_length: int = 40) -> str:
        """Truncate long filenames for progress display.

        Args:
            name: Filename to truncate
            max_length: Maximum length before truncation

        Returns:
            Truncated filename with ellipsis if needed
        """
        if len(name) <= max_length:
            return name
        # Keep the extension visible
        stem = Path(name).stem
        ext = Path(name).suffix
        # Reserve space for extension (including dot) and ellipsis (3 chars)
        available = max_length - len(ext) - 3
        if available > 0:
            return f"{stem[:available]}...{ext}"
        # Edge case: extension itself is very long
        return f"{name[:max_length-3]}..."

    # Initialize telemetry tracking
    from mosaic.telemetry import TelemetryTracker

    tracker = TelemetryTracker.get_instance()
    analysis_id = str(uuid.uuid4())
    start_time = time.time()
    session_hash = request.session_hash if request else None

    # Extract user info for telemetry (HF Spaces only)
    # gr.LoginButton() OAuth provides user info via OAuthProfile
    user_info = extract_user_info(request, IS_HF_SPACES, profile, session_id)

    # Wait for core models download to complete (Paladin models can continue in background)
    if _model_download_thread is not None and not _core_models_complete:
        logger.info("Waiting for core models to download...")
        progress(0, desc="Waiting for core models to download...")

        while not _core_models_complete:
            time.sleep(0.5)
        logger.info(
            "Core models ready, proceeding with analysis (Paladin models may still be downloading)"
        )

    if slides is None or len(slides) == 0:
        raise gr.Error("Please upload at least one slide.")
    if run_control.MAX_SLIDES_PER_RUN and len(slides) > run_control.MAX_SLIDES_PER_RUN:
        raise gr.Error(
            f"Please analyze at most {run_control.MAX_SLIDES_PER_RUN} slides per "
            f"run on the public Space ({len(slides)} selected). Larger batches "
            "can be run with the Mosaic command line or Docker image."
        )
    if user_dir is None:
        if request is not None:
            user_dir = create_user_directory(None, request)
        if user_dir is None:
            # Fallback to temp directory if session hash not available
            import tempfile

            user_dir = Path(tempfile.mkdtemp(prefix="mosaic_"))
    # The session folder may have been reaped while the tab sat idle.
    user_dir = Path(user_dir)
    user_dir.mkdir(parents=True, exist_ok=True)

    # Handle empty settings_input (e.g., when dataframe is hidden for single slide)
    # Regenerate settings from dropdowns if settings_input is empty
    if settings_input is None or len(settings_input) == 0:
        logger.info("Settings dataframe is empty, regenerating from dropdown values")
        settings = []
        for file in slides:
            filename = file.name if hasattr(file, "name") else file
            slide_name = Path(filename).name
            settings.append(
                [
                    slide_name,
                    site_type,
                    sex,
                    tissue_site,
                    cancer_subtype,
                    # ihc_subtype,  # Not yet in use
                    seg_config,
                    Path(slide_name).stem,  # Sample ID defaults to slide stem
                ]
            )
        settings_input = pd.DataFrame(settings, columns=SETTINGS_COLUMNS)
        settings_input["Sample ID"] = default_sample_ids(list(settings_input["Slide"]))
    elif len(slides) == 1 and len(settings_input) == 1:
        # With one slide the settings table (and settings-CSV upload) is hidden,
        # so the dropdowns are the only source of settings. Each dropdown change
        # reaches the hidden row via a server round-trip; clicking Analyze
        # before it returns would analyze the previous value. Apply the
        # dropdown values directly so the slide always uses what is shown.
        settings_input = settings_input.copy()
        for column, value in (
            ("Site Type", site_type),
            ("Sex", "" if sex in (None, "Unknown") else sex),
            ("Tissue Site", tissue_site),
            ("Cancer Subtype", cancer_subtype),
            ("Segmentation Config", seg_config),
        ):
            settings_input[column] = value

    validated = validate_settings(
        settings_input,
        cancer_subtype_name_map,
        cancer_subtypes,
        reversed_cancer_subtype_name_map,
    )
    # validate_settings returns gr.skip() when the DataFrame is unchanged
    # (to prevent the .change feedback loop in the UI).  In the pipeline we
    # want the original DataFrame in that case, not the sentinel object.
    if isinstance(validated, pd.DataFrame):
        settings_input = validated
    if len(slides) != len(settings_input):
        raise gr.Error("Missing settings for uploaded slides")
    settings_input = align_settings_to_slides(
        settings_input, [Path(_slide_path(s)).name for s in slides]
    )

    # Fail early with a clear message for files that are not readable slides
    # (the upload widget only checks the extension).
    for slide in slides:
        error = slide_read_error(_slide_path(slide))
        if error:
            raise gr.Error(error)

    # Sex is only required when Aeon must infer the cancer subtype.
    aeon_rows = settings_input["Cancer Subtype"].isin(["Unknown", None, ""])
    missing_sex = (
        settings_input["Sex"].isna()
        | (settings_input["Sex"] == "")
        | (settings_input["Sex"] == None)
    )
    if (aeon_rows & missing_sex).any():
        raise gr.Error(
            "Sex is required for slides with Cancer Subtype set to Unknown "
            "(Aeon inference required). Please select Male or Female."
        )

    # Build sample groups: sample_id → list of (idx, slide_path, row)
    # When all sample IDs are unique, this is identical to the original per-slide loop.
    settings_input = fill_blank_sample_ids(settings_input)
    sample_groups: dict = {}
    for idx in range(len(slides)):
        row = settings_input.iloc[idx]
        sid = str(row["Sample ID"])
        sample_groups.setdefault(sid, []).append((idx, slides[idx], row))

    is_multi_slide = any(len(v) > 1 for v in sample_groups.values())
    if is_multi_slide:
        logger.info(
            f"Multi-slide sample mode: {len(slides)} slides → {len(sample_groups)} samples"
        )

    all_slide_masks = []
    all_aeon_results = []
    all_paladin_results = []
    no_biomarker_notes = []
    cached_slides = 0

    # Log analysis start event
    tracker.log_usage_event(
        event_type="analysis_start",
        analysis_id=analysis_id,
        session_hash=session_hash,
        slide_count=len(slides),
        site_type=site_type,
        cancer_subtype=cancer_subtype,
        seg_config=seg_config,
        gpu_type=GPU_TYPE,
        is_logged_in=user_info.is_logged_in,
        hf_username=user_info.username,
    )

    # Disable analyze and clear buttons during analysis.
    # Use gr.skip() for Dataframe outputs to avoid sending empty DataframeData
    # to the browser — even an empty DataframeData update can trigger TanStack
    # Table type-inference reactivity before the component is visible.
    yield (
        gr.skip(),  # settings_input (unchanged)
        [],  # slide_masks (empty initially)
        gr.update(visible=False),  # aeon_output_table: previous run's results
        gr.update(visible=False),  # aeon_note
        gr.DownloadButton(visible=False),  # aeon_download_button (hidden)
        # Cleared as an update, not a bare value: Gradio streams a generator's
        # outputs as diffs, and a value followed by gr.skip() diffs to "delete
        # data", which makes the browser's table throw and drop later updates.
        gr.update(value=empty_paladin_table()),  # paladin_output_table
        gr.update(visible=False),  # paladin_note
        gr.DownloadButton(visible=False),  # paladin_download_button (hidden)
        user_dir,  # user_dir_state (unchanged)
        gr.update(interactive=False),  # Disable analyze button
        gr.update(interactive=False),  # Disable clear button
    )

    # Defer model loading until needed - skip GPU loading if all slides have cached results
    # On T4: Reuse global cache if already loaded, otherwise load on first cache miss
    # On high-memory GPUs: Load on first cache miss for batch, per-slide for single
    global _global_model_cache
    model_cache = None

    if IS_T4_GPU and _global_model_cache is not None:
        logger.info("T4: Reusing pre-loaded models from global cache")
        model_cache = _global_model_cache

    # Cached results need no GPU, so a run only queues for a GPU slot when it
    # first has to compute something; cached-only runs never wait.
    gpu_ticket = None
    told_waiting = False
    # Cancel button, closed tab and time limits stop the run cooperatively
    # (checked at each stage and each tqdm step; see run_control).
    rc = RunControl(alive=run_control.gradio_event_alive())
    rc.on_tick = lambda: gpu_ticket is not None and gpu_queue.touch(gpu_ticket)
    run_control.install_progress_hook()
    run_control.register(rc, session_hash, progress)
    # One GPU run per signed-in user (anonymous users: per browser session).
    gpu_owner = user_info.username or session_hash
    stopped_note = None

    def _wait_progress(ahead, eta_sec):
        nonlocal told_waiting
        rc.check()  # cancelled or disconnected while waiting
        message = format_wait(ahead, eta_sec)
        if not told_waiting:
            told_waiting = True
            gr.Info(message)
        progress(0.0, desc=message)

    def _take_gpu_slot():
        nonlocal model_cache
        if not health.is_healthy():
            raise gr.Error(
                "Mosaic hit an unrecoverable GPU error and is restarting. "
                "Please try again in a few minutes."
            )
        try:
            ticket = gpu_queue.acquire(on_wait=_wait_progress, owner=gpu_owner)
        except GpuBusyError as e:
            raise gr.Error(str(e)) from e
        rc.start_gpu()
        # Another run may have loaded the shared T4 models while we waited.
        if model_cache is None and IS_T4_GPU and _global_model_cache is not None:
            model_cache = _global_model_cache
        return ticket

    def _release_gpu():
        """Free models and the GPU slot (idempotent).

        Called before the error-path yield: when the run was cancelled nobody
        resumes the generator, so its finally block may not run until GC.
        """
        nonlocal gpu_ticket
        if gpu_ticket is None:
            return
        try:
            if model_cache is not None and not IS_T4_GPU:
                logger.info("Cleaning up model cache after batch")
                model_cache.cleanup()
            elif IS_T4_GPU and model_cache is not None:
                logger.info(
                    "T4: Keeping core models loaded, cleaning up Paladin models only"
                )
                model_cache.cleanup_paladin()
        finally:
            gpu_queue.release(gpu_ticket)
            gpu_ticket = None
            health.release_memory()

    try:
        # ---------------------------------------------------------------
        # Process samples. For single-slide samples (the common case) the
        # path is identical to the original per-slide loop.  For multi-slide
        # samples we run a 2-phase pipeline:
        #   Phase 1 – extract features from every slide in the sample.
        #   Phase 2 – aggregate with aggregate_sample_features() then infer.
        # ---------------------------------------------------------------

        total_samples = len(sample_groups)
        sample_idx = 0
        in_use = [user_dir] + [Path(_slide_path(s)).parent for s in slides]

        for sample_id, slide_list in sample_groups.items():
            # Keep this run's folders fresh so reap_ephemeral leaves them alone.
            touch_dirs(in_use)
            if rc.run_budget_exceeded():
                minutes = round(rc.max_run_sec / 60)
                stopped_note = (
                    f"> ⚠️ **Stopped after {sample_idx} of {total_samples} "
                    f"samples:** runs on the public Space are limited to "
                    f"{minutes} min of GPU time. Analyze the remaining slides "
                    "in a new run, or use the Mosaic command line or Docker "
                    "image for large batches."
                )
                logger.warning(stopped_note)
                gr.Warning(stopped_note.lstrip("> "))
                break
            rc.start_sample()
            rc.check()

            # ---- progress label helper ----
            class SlideProgressWrapper:
                def __init__(self, base_progress, s_idx, total, label):
                    self.base_progress = base_progress
                    self.s_idx = s_idx
                    self.total = total
                    self.label = _truncate_name(label)

                def __call__(self, current_progress=None, desc=None):
                    rc.check()  # cancel, disconnect, limits; feeds the watchdog
                    prefix = f"Sample {self.s_idx + 1}/{self.total}: {self.label}"
                    full_desc = f"{prefix} - {desc}" if desc else prefix
                    if current_progress is not None:
                        start = self.s_idx / self.total
                        end = (self.s_idx + 1) / self.total
                        self.base_progress(
                            start + current_progress * (end - start), desc=full_desc
                        )
                    else:
                        self.base_progress(self.s_idx / self.total, desc=full_desc)

                @property
                def track_tqdm(self):
                    return True

                def __getattr__(self, name):
                    return getattr(self.base_progress, name)

            sample_progress = SlideProgressWrapper(
                progress, sample_idx, total_samples, sample_id
            )
            sample_progress()

            first_row = slide_list[0][2]
            for conflict in sample_metadata_conflicts(row for _, _, row in slide_list):
                logger.warning(f"[{sample_id}] {conflict}")
                gr.Warning(f"Sample {sample_id}: {conflict}")

            if len(slide_list) == 1:
                # ---- Single-slide sample: original path (with TCGA cache) ----
                idx, slide_path, row = slide_list[0]
                slide_name = row["Slide"]
                logger.info(
                    f"[sample {sample_idx + 1}/{total_samples}] {sample_id} — 1 slide"
                )

                slide_mask, aeon_results, paladin_results = None, None, None
                is_tcga_slide = False
                file_uuid = None

                try:
                    tcga_cache_dir = get_tcga_cache_directory()
                    slide_path_obj = Path(slide_path)
                    if tcga_cache_dir in slide_path_obj.parents:
                        file_uuid = slide_path_obj.parent.name
                        is_tcga_slide = True
                        settings_hash = compute_settings_hash(
                            seg_config=row["Segmentation Config"],
                            site_type=row["Site Type"],
                            sex=row["Sex"],
                            tissue_site=row.get("Tissue Site", "Unknown"),
                            cancer_subtype=row["Cancer Subtype"],
                            ihc_subtype=row.get("IHC Subtype", ""),
                            paladin_weights=paladin_weights,
                        )
                        cached = load_analysis_results(file_uuid, settings_hash)
                        if cached is not None:
                            slide_mask, aeon_results, paladin_results = cached
                            cached_slides += 1
                            logger.info(
                                f"Using cached results for {file_uuid}/{settings_hash}"
                            )
                except Exception as e:
                    logger.warning(
                        f"Failed to check/load cached results for slide: {e}. "
                        "Proceeding with fresh analysis."
                    )

                if (
                    slide_mask is None
                    or aeon_results is None
                    or paladin_results is None
                ):
                    if gpu_ticket is None:
                        gpu_ticket = _take_gpu_slot()
                        if is_tcga_slide and file_uuid is not None:
                            # A run ahead of us may have just computed it.
                            cached = load_analysis_results(file_uuid, settings_hash)
                            if cached is not None:
                                slide_mask, aeon_results, paladin_results = cached
                                cached_slides += 1
                                _release_gpu()
                                logger.info(
                                    f"Cached while waiting: {file_uuid}/{settings_hash}"
                                )
                if (
                    slide_mask is None
                    or aeon_results is None
                    or paladin_results is None
                ):
                    if model_cache is None:
                        if IS_T4_GPU:
                            progress(
                                0.0, desc="Loading models (one-time initialization)"
                            )
                            _global_model_cache = load_all_models(
                                use_gpu=True, aggressive_memory_mgmt=None
                            )
                            model_cache = _global_model_cache
                        elif len(slides) > 1:
                            progress(0.0, desc="Loading models for batch processing")
                            model_cache = load_all_models(
                                use_gpu=True, aggressive_memory_mgmt=None
                            )

                    slide_mask, aeon_results, paladin_results = analyze_slide(
                        slide_path=slide_path,
                        seg_config=row["Segmentation Config"],
                        site_type=row["Site Type"],
                        sex=row["Sex"],
                        tissue_site=row.get("Tissue Site", "Unknown"),
                        cancer_subtype=row["Cancer Subtype"],
                        cancer_subtype_name_map=cancer_subtype_name_map,
                        ihc_subtype=row.get("IHC Subtype", ""),
                        num_workers=DEFAULT_NUM_WORKERS,
                        progress=sample_progress,
                        request=request,
                        model_cache=model_cache,
                        analysis_id=analysis_id,
                        session_hash=session_hash,
                        profile=profile,
                        session_id=session_id,
                        paladin_weights=paladin_weights,
                    )

                    if is_tcga_slide and file_uuid is not None:
                        try:
                            settings_hash = compute_settings_hash(
                                seg_config=row["Segmentation Config"],
                                site_type=row["Site Type"],
                                sex=row["Sex"],
                                tissue_site=row.get("Tissue Site", "Unknown"),
                                cancer_subtype=row["Cancer Subtype"],
                                ihc_subtype=row.get("IHC Subtype", ""),
                                paladin_weights=paladin_weights,
                            )
                            save_analysis_results(
                                file_uuid=file_uuid,
                                settings_hash=settings_hash,
                                aeon_results=aeon_results,
                                paladin_results=paladin_results,
                                slide_mask=slide_mask,
                            )
                            try:
                                upload_results_to_hf(file_uuid)
                            except Exception as upload_error:
                                logger.warning(
                                    f"Failed to upload to HF for {file_uuid}: {upload_error}"
                                )
                        except Exception as e:
                            logger.warning(
                                f"Failed to save cached results for {file_uuid}: {e}"
                            )

                # Save per-user results
                _save_to_my_results(
                    user_info,
                    analysis_id=f"{analysis_id}_{idx}",
                    slide_id=slide_ids.get(slide_name, "") if slide_ids else "",
                    slide_name=slide_name,
                    settings=_settings_record(row, paladin_weights),
                    aeon_results=aeon_results,
                    paladin_results=paladin_results,
                    slide_mask=slide_mask,
                    provenance=run_provenance,
                )

                # Collect results
                note = _no_biomarker_note(
                    sample_id,
                    aeon_results,
                    paladin_results,
                    row["Cancer Subtype"] not in ("Unknown", None, ""),
                )
                if note:
                    no_biomarker_notes.append(note)
                if slide_mask is not None:
                    mask_filename = (
                        f"{Path(slide_name).stem}_{analysis_id[:8]}_mask.png"
                    )
                    saved = _save_mask_as_png(slide_mask, mask_filename)
                    all_slide_masks.append(
                        (saved if saved is not None else slide_mask, slide_name)
                    )
                if aeon_results is not None:
                    aeon_results = aeon_results.rename(
                        columns={"Confidence": sample_id}
                    )
                    all_aeon_results.append(aeon_results)
                if paladin_results is not None:
                    paladin_results.insert(
                        0, "Slide", pd.Series([sample_id] * len(paladin_results))
                    )
                    all_paladin_results.append(paladin_results)

            else:
                # ---- Multi-slide sample: 2-phase extraction + aggregation ----
                # Results describe the sample, not any one slide, so they are
                # never written to the per-slide TCGA results cache.
                logger.info(
                    f"[sample {sample_idx + 1}/{total_samples}] {sample_id} — "
                    f"{len(slide_list)} slides"
                )

                # Ensure models are loaded
                if gpu_ticket is None:
                    gpu_ticket = _take_gpu_slot()
                if model_cache is None:
                    progress(0.0, desc="Loading models for multi-slide sample")
                    model_cache = load_all_models(
                        use_gpu=True, aggressive_memory_mgmt=None
                    )
                    if IS_T4_GPU:
                        _global_model_cache = model_cache

                # Phase 1: extract features from each slide
                per_slide_features = []
                per_slide_coords = []
                per_slide_masks = []
                per_sample_ids = []
                used_slides = []
                no_tissue_slides = []
                first_mask = None

                for slide_sub_idx, (idx, slide_path, row) in enumerate(slide_list):
                    slide_name = row["Slide"]
                    logger.info(
                        f"  [{slide_sub_idx + 1}/{len(slide_list)}] Extracting features: {slide_name}"
                    )

                    def _sub_progress(
                        frac=None,
                        desc=None,
                        *,
                        _base=sample_progress,
                        _sub=slide_sub_idx,
                        _total=len(slide_list),
                    ):
                        # Scale within the extraction half of this sample's slot
                        sub_frac = (_sub + (frac or 0)) / _total * 0.5
                        _base(sub_frac, desc=desc)

                    slide_mask, features, coords = extract_slide_features(
                        slide_path=slide_path,
                        seg_config=row["Segmentation Config"],
                        num_workers=DEFAULT_NUM_WORKERS,
                        progress=_sub_progress,
                        model_cache=model_cache,
                    )

                    if features is None:
                        note = (
                            f"Sample {sample_id}: no tissue found in {slide_name}; "
                            "it was left out of the sample."
                        )
                        logger.warning(note)
                        gr.Warning(note)
                        no_tissue_slides.append(slide_name)
                        continue

                    used_slides.append(slide_name)
                    if first_mask is None:
                        first_mask = slide_mask
                    per_slide_features.append(features)
                    per_slide_coords.append(coords)
                    per_sample_ids.append(sample_id)
                    if slide_mask is not None:
                        mask_filename = (
                            f"{Path(slide_name).stem}_{analysis_id[:8]}_mask.png"
                        )
                        saved = _save_mask_as_png(slide_mask, mask_filename)
                        per_slide_masks.append(
                            (saved if saved is not None else slide_mask, slide_name)
                        )

                if not per_slide_features:
                    note = (
                        f"Sample {sample_id}: no tissue found in any of its "
                        "slides, so it has no results."
                    )
                    logger.warning(note)
                    gr.Warning(note)
                    sample_idx += 1
                    continue

                # Aggregate per-slide features into one array per sample
                sample_progress(
                    0.5, desc=f"Aggregating {len(per_slide_features)} slides"
                )
                agg_dict = aggregate_sample_features(
                    per_slide_features, per_slide_coords, per_sample_ids
                )
                agg_features, _ = agg_dict[sample_id]
                logger.info(
                    f"Aggregated {sample_id}: {agg_features.shape[0]} tiles from "
                    f"{len(per_slide_features)} slides"
                )

                # Phase 2: run Aeon + Paladin on aggregated features
                from mosaic.inference.data import encode_sex, encode_tissue_site

                sex_idx_val = (
                    encode_sex(first_row["Sex"]) if first_row.get("Sex") else None
                )
                ts_idx_val = encode_tissue_site(first_row.get("Tissue Site", "Unknown"))

                aeon_results, paladin_results = run_inference_from_features(
                    features=agg_features,
                    site_type=first_row["Site Type"],
                    sex_idx=sex_idx_val,
                    tissue_site_idx=ts_idx_val,
                    cancer_subtype=first_row["Cancer Subtype"],
                    cancer_subtype_name_map=cancer_subtype_name_map,
                    model_cache=model_cache,
                    num_workers=DEFAULT_NUM_WORKERS,
                    progress=lambda frac=None, desc=None: sample_progress(
                        0.5 + (frac or 0) * 0.5, desc=desc
                    ),
                    paladin_weights=paladin_weights,
                )

                settings = _settings_record(first_row, paladin_weights)
                settings["sample_id"] = sample_id
                settings["slides"] = used_slides
                if no_tissue_slides:
                    settings["slides_without_tissue"] = no_tissue_slides
                _save_to_my_results(
                    user_info,
                    analysis_id=f"{analysis_id}_{slide_list[0][0]}",
                    # tied to no single slide: deleting one of its slides in
                    # My Files keeps the sample's result
                    slide_id="",
                    slide_name=(
                        f"{sample_id} ({len(used_slides)} "
                        f"slide{'s' if len(used_slides) != 1 else ''})"
                    ),
                    settings=settings,
                    aeon_results=aeon_results,
                    paladin_results=paladin_results,
                    slide_mask=first_mask,
                    provenance=run_provenance,
                )

                # Collect results for this sample
                note = _no_biomarker_note(
                    sample_id,
                    aeon_results,
                    paladin_results,
                    first_row["Cancer Subtype"] not in ("Unknown", None, ""),
                )
                if note:
                    no_biomarker_notes.append(note)
                all_slide_masks.extend(per_slide_masks)
                if aeon_results is not None:
                    aeon_results = aeon_results.rename(
                        columns={"Confidence": sample_id}
                    )
                    all_aeon_results.append(aeon_results)
                if paladin_results is not None:
                    paladin_results.insert(
                        0, "Slide", pd.Series([sample_id] * len(paladin_results))
                    )
                    all_paladin_results.append(paladin_results)

            sample_idx += 1

            # Yield incremental UI update after each sample.
            # Use gr.skip() for Dataframe outputs to avoid triggering TanStack
            # type-inference on empty/stale data while analysis is still running.
            yield (
                gr.skip(),
                all_slide_masks.copy(),
                gr.skip(),
                gr.skip(),  # aeon_note
                gr.DownloadButton(visible=False),
                gr.skip(),
                gr.skip(),  # paladin_note
                gr.DownloadButton(visible=False),
                user_dir,
                gr.update(interactive=False),
                gr.update(interactive=False),
            )

        # Log analysis complete event (successful completion)
        duration_sec = time.time() - start_time
        tracker.log_usage_event(
            event_type="analysis_complete",
            analysis_id=analysis_id,
            session_hash=session_hash,
            slide_count=len(slides),
            duration_sec=duration_sec,
            success=True,
            cached_slide_count=cached_slides if cached_slides > 0 else None,
            gpu_type=GPU_TYPE,
            is_logged_in=user_info.is_logged_in,
            hf_username=user_info.username,
        )

        # In the background: the upload (and its merge with the repository's
        # copy) shouldn't hold up the user's results.
        threading.Thread(target=tracker.upload_to_hf, daemon=True).start()
        progress(0.99, desc="Analysis complete, wrapping up results")

    except (Exception, AnalysisStopped) as e:
        if gpu_ticket is not None and not isinstance(e, AnalysisStopped):
            # Free GPU memory after OOM; restart if the CUDA context is broken.
            health.handle_analysis_error(e)
        _release_gpu()
        run_control.unregister(rc, session_hash)
        if isinstance(e, AnalysisStopped):
            logger.info(f"Analysis {analysis_id} stopped: {e}")
        tracker.log_failure_event(
            error_type=type(e).__name__,
            error_message=str(e),
            error_stage="analysis_pipeline",
            analysis_id=analysis_id,
            session_hash=session_hash,
            slide_count=len(slides) if slides else 0,
            gpu_type=GPU_TYPE,
            is_logged_in=user_info.is_logged_in,
            hf_username=user_info.username,
        )
        # Re-enable buttons before re-raising so the UI doesn't stay locked
        yield (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),  # aeon_note
            gr.skip(),
            gr.skip(),
            gr.skip(),  # paladin_note
            gr.skip(),
            gr.skip(),
            gr.update(interactive=True),
            gr.update(interactive=True),
        )
        if isinstance(e, AnalysisStopped):
            raise gr.Error(str(e)) from None
        raise

    finally:
        # Only the run holding the GPU slot may free models; a cached-only run
        # shares the T4 global cache with whichever run is computing.
        _release_gpu()
        run_control.unregister(rc, session_hash)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    combined_paladin_results = (
        pd.concat(all_paladin_results, ignore_index=True)
        if all_paladin_results
        else pd.DataFrame()
    )
    # Hide Aeon results when all slides had a user-supplied cancer subtype
    # (Aeon inference was skipped, so showing a synthetic 100% row is not useful)
    all_subtypes_known = all(
        row["Cancer Subtype"] not in ["Unknown", None, ""]
        for _, row in settings_input.iterrows()
    )

    # Use gr.update() (not gr.DataFrame()) so only `value` and `visible` are sent
    # to the browser in the final yield.  Sending `datatype` simultaneously with
    # `data` triggers a circular Svelte 5 reactive dependency in TanStack Table
    # that freezes the browser renderer.  The component's `datatype` is fixed at
    # initialisation time in app.py and must never be changed mid-session.
    combined_aeon_results = gr.update(visible=False)
    aeon_note_update = gr.update(visible=False)
    aeon_output = gr.DownloadButton(visible=False)
    if all_subtypes_known:
        # Say why the Aeon table is missing instead of leaving a silent gap.
        given = ", ".join(sorted(set(settings_input["Cancer Subtype"].astype(str))))
        aeon_note_update = gr.update(
            value=f"> **Aeon not run:** cancer subtype was provided ({given}).",
            visible=True,
        )
    if all_aeon_results and not all_subtypes_known:
        combined_aeon_results = pd.concat(all_aeon_results, axis=1)
        combined_aeon_results.reset_index(inplace=True)

        combined_aeon_results = combined_aeon_results.round(3)
        cancer_subtype_names = [
            f"{get_oncotree_code_name(code)} ({code})"
            for code in combined_aeon_results["Cancer Subtype"]
        ]
        combined_aeon_results["Cancer Subtype"] = cancer_subtype_names

        user_dir.mkdir(parents=True, exist_ok=True)
        aeon_output_path = user_dir / f"aeon_results-{timestamp}-{analysis_id[:8]}.csv"
        combined_aeon_results.to_csv(aeon_output_path)

        combined_aeon_results = gr.update(value=combined_aeon_results, visible=True)
        aeon_note_update = gr.update(value=AEON_NOTE, visible=True)
        aeon_output = gr.DownloadButton(value=aeon_output_path, visible=True)

    # Convert Oncotree codes to names for display
    paladin_output = gr.DownloadButton(visible=False)
    paladin_note_update = gr.update(visible=False)
    if len(combined_paladin_results) > 0:
        # MSI-high slides skip their MSS-specific biomarkers by design; say so,
        # otherwise a lone MSI_TYPE row looks like a failed analysis.
        msi_notes = []
        msi_rows = combined_paladin_results[
            combined_paladin_results["Biomarker"] == "MSI_TYPE"
        ]
        for _, msi in msi_rows.iterrows():
            score = pd.to_numeric(msi["Prob. Present"], errors="coerce")
            if pd.notna(score) and score >= 0.5:
                where = msi["Slide"] if "Slide" in msi else msi["Cancer Subtype"]
                msi_notes.append(
                    f"> **MSI-high ({score:.2f}) for {where}:** MSS-specific "
                    "biomarkers were not run."
                )
            elif pd.isna(score):
                where = msi["Slide"] if "Slide" in msi else msi["Cancer Subtype"]
                msi_notes.append(
                    f"> **MSI status unknown for {where}:** the MSI model failed, "
                    "so MSS-specific biomarkers were not run."
                )

        subtype_codes = combined_paladin_results["Cancer Subtype"].copy()
        cancer_subtype_names = [
            f"{get_oncotree_code_name(code)} ({code})" for code in subtype_codes
        ]
        combined_paladin_results["Cancer Subtype"] = cancer_subtype_names

        # Ensure Score is numeric before rounding
        combined_paladin_results["Prob. Present"] = pd.to_numeric(
            combined_paladin_results["Prob. Present"], errors="coerce"
        )
        combined_paladin_results["Prob. Present"] = combined_paladin_results[
            "Prob. Present"
        ].round(3)

        user_dir.mkdir(parents=True, exist_ok=True)
        paladin_output_path = (
            user_dir / f"paladin_results-{timestamp}-{analysis_id[:8]}.csv"
        )
        combined_paladin_results.to_csv(paladin_output_path, index=False)
        paladin_output = gr.DownloadButton(value=paladin_output_path, visible=True)

        # Models that failed have no probability: keep them out of the table
        # (blank in the CSV) and say so, rather than letting them vanish.
        failed = combined_paladin_results["Prob. Present"].isna()
        failure_notes = []
        if failed.any():
            names = ", ".join(combined_paladin_results.loc[failed, "Biomarker"])
            failure_notes.append(
                f"> ⚠️ **{int(failed.sum())} biomarker model(s) failed to run** "
                f"and are not shown (blank in the CSV): {names}. Please re-run "
                "the analysis; if it persists, report it."
            )
            logger.warning(f"Paladin models failed: {names}")

        paladin_note_update = gr.update(
            value="\n\n".join(
                [
                    PALADIN_NOTE,
                    *([stopped_note] if stopped_note else []),
                    *failure_notes,
                    *msi_notes,
                    *no_biomarker_notes,
                    f"<small>Run info: {format_provenance(run_provenance)}</small>",
                ]
            ),
            visible=True,
        )
        # The CSV keeps full subtype names; the table shows the OncoTree code
        # (the full name is in the Aeon table) so rows stay one line high.
        combined_paladin_results["Cancer Subtype"] = subtype_codes.values
        combined_paladin_results = combined_paladin_results[~failed.values]

    elif no_biomarker_notes:
        # No sample had biomarker predictions: say why instead of leaving
        # the Paladin section empty.
        paladin_note_update = gr.update(
            value="\n\n".join(
                [
                    *([stopped_note] if stopped_note else []),
                    *no_biomarker_notes,
                    f"<small>Run info: {format_provenance(run_provenance)}</small>",
                ]
            ),
            visible=True,
        )

    progress(1.0, desc="All done!")

    # Final yield with complete results
    # Hide settings table if only one slide, keep visible for multiple slides
    settings_visible = len(slides) > 1

    # Store final results before cleanup
    final_slide_masks = all_slide_masks
    final_combined_paladin = (
        combined_paladin_results if len(combined_paladin_results) > 0 else None
    )

    # Memory cleanup: Clear intermediate data structures from RAM
    import gc

    all_slide_masks = None
    all_aeon_results = None
    all_paladin_results = None
    combined_paladin_results = None

    # Force garbage collection to free Python memory
    gc.collect()

    yield (
        gr.update(
            value=settings_input, visible=settings_visible
        ),  # Hide if single slide
        final_slide_masks,
        combined_aeon_results,
        aeon_note_update,
        aeon_output,
        gr.update(
            value=final_combined_paladin,
            visible=final_combined_paladin is not None,
        ),
        paladin_note_update,
        paladin_output,
        user_dir,
        gr.update(interactive=True),  # Re-enable analyze button
        gr.update(interactive=True),  # Re-enable clear button
    )
