"""Gradio web interface for Mosaic.

This module provides the web-based user interface for analyzing whole slide images.
It includes functionality for:
- Multi-slide upload and analysis
- TCGA slide fetching by ID (UUID or barcode)
- Settings configuration (site type, cancer subtype, IHC subtype, segmentation)
- Results visualization and export
- CSV-based batch processing

The analysis pipeline (``analyze_slides``, model-download state, cancer-subtype
maps) lives in ``mosaic.ui.pipeline`` and is re-exported here for backward
compatibility.
"""

import contextlib
import os
import tempfile
import threading
import time
from typing import Optional

import gradio as gr
import pandas as pd
from pathlib import Path
from loguru import logger

from mosaic.ui.utils import (
    create_user_directory,
    load_settings,
    validate_settings,
    get_tissue_sites,
    IHC_SUBTYPES,
    SEX_OPTIONS,
    SETTINGS_COLUMNS,
)
from mosaic import health, run_control
from mosaic.gpu_queue import gpu_queue
from mosaic.hardware import DEFAULT_CONCURRENCY_LIMIT, IS_HF_SPACES
from mosaic.settings import (
    DEFAULT_PALADIN_WEIGHTS,
    PALADIN_WEIGHTS_LABELS,
    default_sample_ids,
    keep_settings_for_slides,
)
from mosaic.slide_validation import slide_read_error
from mosaic.tcga import (
    download_results_from_hf,
    fetch_slide,
    get_case_metadata,
    validate_slide_id,
    GDCError,
    GDCInvalidIDError,
    GDCNotFoundError,
    GDCAccessDeniedError,
    GDCNetworkError,
)

# Pipeline module owns globals (cancer subtype maps, model-download state).
# Access via ``_pipeline.<name>`` so that mutations in pipeline.py are visible
# here without re-importing.
from mosaic.ui import pipeline as _pipeline

# Backward-compatible re-exports — external callers (tests, gradio_app.py) import
# these names from ``mosaic.ui.app`` and must continue to work unchanged.
from mosaic.ui.pipeline import (  # noqa: F401
    PALADIN_COLUMNS,
    analyze_slides,
    empty_paladin_table,
    set_cancer_subtype_maps,
    cancer_subtype_name_map,
)

current_dir = Path(__file__).parent.parent

# The terms in LICENSE govern Mosaic (not an open-source license). Shown under
# the title so users see them before uploading anything, and served readably at
# /terms (HF's file viewer shows LICENSE as unwrapped, "highlighted" code).
# Relative, so it also works under a root path; the help uses the public URL
# because Gradio's Markdown opens only external links in a new tab (a same-frame
# link would leave the app and cancel a running analysis).
TERMS_URL = "terms"
TERMS_NOTICE = (
    "<b>Research use only.</b> Mosaic is for academic research and non-commercial "
    "use; it is not for diagnosis, treatment or patient care. Use of Mosaic, its "
    "models and its outputs is subject to the "
    f'<a href="{TERMS_URL}" target="_blank" rel="noopener">MSK Terms of Use</a>. '
    "Do not upload slides containing personally identifiable or protected "
    "health information."
)
LICENSE_PATH = Path(__file__).resolve().parents[3] / "LICENSE"


def terms_html() -> str:
    """LICENSE as a readable page: its text verbatim, in paragraphs."""
    import html
    import re

    text = LICENSE_PATH.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    title, body = html.escape(paragraphs[0]), paragraphs[1:]

    def paragraph(p):
        escaped = html.escape(p, quote=False).replace("\n", "<br>")
        # Web addresses and email addresses in the text become links.
        linked = re.sub(
            r"https?://[^\s<>()]+[^\s<>().,;]",
            lambda m: f'<a href="{html.escape(m.group(0))}">{m.group(0)}</a>',
            escaped,
        )
        linked = re.sub(
            r"(?<![/\w])[\w.+-]+@[\w-]+(\.[\w-]+)+",
            lambda m: f'<a href="mailto:{html.escape(m.group(0))}">{m.group(0)}</a>',
            linked,
        )
        return f"<p>{linked}</p>"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 16px/1.65 system-ui, -apple-system, "Segoe UI", sans-serif;
          max-width: 46rem; margin: 2.5rem auto; padding: 0 1.25rem;
          color: #1f2937; background: #fff; }}
  @media (prefers-color-scheme: dark) {{
    body {{ color: #e5e7eb; background: #111827; }} a {{ color: #93c5fd; }} }}
  h1 {{ font-size: 1.6rem; }}
  p {{ margin: 0 0 1rem; }}
  nav {{ margin-bottom: 1.5rem; }}
</style></head>
<body>
<nav><a href="./">&larr; Back to Mosaic</a></nav>
<h1>{title}</h1>
{"".join(paragraph(p) for p in body)}
<nav><a href="./">&larr; Back to Mosaic</a></nav>
</body></html>"""


# On phones the result tables squeezed their columns until values broke
# mid-word; keep a readable width and let the table scroll sideways instead.
_NARROW_CSS = """
/* The terms notice under the title: visible, not shouting. */
#terms-notice {
    border-left: 4px solid var(--color-accent);
    padding: 0.4em 0.9em;
    background: var(--background-fill-secondary);
}
/* Per-slide settings: long file names used to wrap one letter per line in a
   squeezed Slide column, and Sample ID was pushed out of view. Names (and
   Sample IDs, which default to them) break anywhere and stop at two lines;
   headers may wrap so the columns fit. */
#settings-table td[data-col="0"] span.text,
#settings-table td[data-col="6"] span.text {
  overflow-wrap: anywhere;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
#settings-table th span.text { white-space: normal; }
#settings-table td:not([data-col="0"]):not([data-col="6"]) span.text,
#settings-table th span.text {
  overflow-wrap: break-word;  /* split a word only if it cannot fit */
  word-break: normal;
}
#settings-table table { font-size: var(--text-sm); }
@media (max-width: 640px) {
  #paladin-results-table table, #aeon-results-table table,
  #settings-table table { min-width: 600px; }
  #paladin-results-table .table-wrap, #aeon-results-table .table-wrap,
  #settings-table .table-wrap {
    overflow-x: auto;
  }
}
"""


def fetched_slide_matches(tcga_id, slide_path) -> bool:
    """True if the TCGA ID (UUID or barcode) names the fetched slide.

    Fetched slides are stored as <cache>/<file UUID>/<barcode>.<UUID>.svs.
    """
    wanted = (tcga_id or "").strip().upper()
    if not wanted or not slide_path:
        return False
    path = Path(slide_path)
    return wanted == path.parent.name.upper() or path.name.upper().startswith(
        wanted + "."
    )


TCGA_FETCH_CONCURRENCY = int(os.environ.get("MOSAIC_TCGA_FETCH_CONCURRENCY", "4"))


async def _terms(_request):
    """The terms of use (LICENSE) as a readable page."""
    from starlette.responses import HTMLResponse

    return HTMLResponse(terms_html())


async def _healthz(_request):
    """Liveness for monitors: 503 once the app is in an unrecoverable state."""
    from starlette.responses import JSONResponse

    from mosaic.build_info import get_provenance

    body, status = health.health_report(gpu_queue.status())
    body["mosaic_commit"] = _deployed_commit(get_provenance)
    return JSONResponse(body, status_code=status)


_DEPLOYED_COMMIT: list = []


def _deployed_commit(get_provenance):
    """GitHub commit of this deploy (cached: provenance runs git)."""
    if not _DEPLOYED_COMMIT:
        _DEPLOYED_COMMIT.append(get_provenance().get("mosaic_commit"))
    return _DEPLOYED_COMMIT[0]


@contextlib.asynccontextmanager
async def _app_lifespan(app):
    """Mount /healthz (and OAuth routes on HF Spaces) on the final app.

    Gradio's launch() recreates the app, but the lifespan handler receives the
    final App instance, so routes added here survive.
    """
    from starlette.routing import Route

    app.routes[:0] = [
        Route("/healthz", _healthz, methods=["GET"]),
        Route("/terms", _terms, methods=["GET"]),
    ]
    if IS_HF_SPACES:
        from mosaic.ui.oauth import create_oauth_lifespan

        async with create_oauth_lifespan(app):
            yield
    else:
        yield


def launch_gradio(server_name, server_port, share):
    # Initialize telemetry and log app start
    from mosaic.telemetry import TelemetryTracker
    import os

    tracker = TelemetryTracker.get_instance()
    tracker.log_app_start()

    # Start downloading models in background
    _pipeline.start_background_model_download()

    # delete_cache: hourly, drop Gradio's temporary uploads/outputs older than
    # a day, so a public deployment does not slowly fill its disk.
    with gr.Blocks(title="Mosaic", delete_cache=(3600, 86400), css=_NARROW_CSS) as demo:
        user_dir_state = gr.State(None)
        slide_ids_state = gr.State(
            {}
        )  # Maps slide filename to slide_id for user storage

        # Add login button for OAuth.
        # On HF Spaces the LoginButton is always hidden because sdk:docker
        # injects the Space owner's identity into request.username, causing
        # the button to show "Logged in as <owner>" for all visitors.
        # Instead we use a custom Markdown with direct OAuth route links.
        # The LoginButton must still exist in the layout so Gradio registers
        # the /login/huggingface and /logout OAuth routes (via expects_oauth).
        login_button = gr.LoginButton(visible=not IS_HF_SPACES)

        if IS_HF_SPACES:
            # LoginButton.activate() registers a load event (_check_login_status)
            # that returns a NEW LoginButton with visible=True, overriding our
            # visible=False. It reads session oauth_info (populated by the HF
            # reverse proxy with the Space owner's identity) and shows
            # "Logout (raylim)" to everyone. Clear the load event so the button
            # stays permanently hidden.
            login_button.load_event_to_attach = None

            # Custom login display — sign-in via markdown link,
            # sign-out via a Gradio button (stays in Gradio event system,
            # avoiding navigation away from the SPA).
            with gr.Row():
                login_status_md = gr.Markdown(
                    value="[Sign in with HuggingFace](/api/auth/login) to save slides and results",
                    visible=True,
                )
                logout_button = gr.Button(
                    "Sign out",
                    visible=False,
                    size="sm",
                    scale=0,
                    min_width=80,
                )

        gr.Markdown(
            "# Mosaic: H&E Whole Slide Image Cancer Subtype and Biomarker Inference"
        )
        gr.Markdown(
            "Upload an H&E whole slide image in SVS or TIFF format, or fetch a slide directly from TCGA. The slide will be processed to infer cancer subtype and relevant biomarkers."
        )
        gr.HTML(TERMS_NOTICE, elem_id="terms-notice")

        # Comprehensive documentation section
        with gr.Accordion("📖 Documentation & Help", open=False):
            gr.Markdown(
                """
## Quick Start Guide

**Single Slide Analysis:**
1. Upload an H&E whole slide image (.svs, .tiff, or .tif)
2. Configure settings:
   - **Sex**: Patient biological sex; required when Cancer Subtype is "Unknown" (Aeon uses it)
   - **Site Type**: Primary tumor or metastatic site
   - **Tissue Site**: Anatomical location (if known)
   - **Cancer Subtype**: Leave as "Unknown" for automatic inference
   - **Segmentation Config**: Choose based on slide type
     - **Biopsy**: For small tissue samples
     - **Resection**: For surgical specimens
     - **TCGA**: For TCGA-compatible slides
3. Click "Analyze" and wait for results

**Fetch from TCGA:**
1. Select "Fetch from TCGA" input mode
2. Enter a TCGA slide ID (UUID or barcode like TCGA-A1-A0SB-01Z-00-DX1)
3. Click "Fetch Slide" (clicking an example fetches it directly) - metadata will auto-fill the dropdowns
4. Review/adjust settings, then click "Analyze"

**Several Slides:**
- Upload several slides at once; a per-slide settings table appears (see "Per-Slide Settings and Samples" below)
- Or upload a settings CSV to fill that table

---

## Input Requirements

**Supported Formats:**
- SVS (Aperio ScanScope Virtual Slide)
- TIFF/TIF (Multi-resolution pyramid TIFF)

**File Requirements:**
- H&E stained whole slide images
- Standard microscopy scanning resolution
- Pyramidal SVS/TIFF readable by the slide reader (unreadable files are rejected on upload)

**Configuration Fields:**
- **Sex**: Male/Female - required when Cancer Subtype is "Unknown" (used by Aeon)
- **Site Type**: Primary vs Metastatic - Affects biomarker interpretation
- **Tissue Site**: 60+ anatomical sites supported (see dropdown)
- **Cancer Subtype**: Use "Unknown" for automatic inference via Aeon model. The list shows the subtypes that have biomarker (Paladin) models; Aeon can also predict subtypes without them, and then no biomarkers are predicted

---

## Per-Slide Settings and Samples

With more than one slide, a **per-slide settings** table appears under the dropdowns:
- Changing a dropdown sets that column for every slide; edit a cell to change one slide
- **Sample ID**: slides that share a Sample ID are **combined into one sample** (their tiles are pooled) and get one set of predictions, e.g. several blocks or levels from the same tumor
- Each slide starts with its own Sample ID (its file name without the extension; `_2`, `_3` added when names repeat), so nothing is combined unless you give slides the same ID; a blank Sample ID also means "its own sample"
- A combined sample uses the first slide's Sex, Site Type, Tissue Site and Cancer Subtype; you are warned if its slides disagree
- Results are labelled by Sample ID (the **Slide** column of the Paladin table, the column headers of the Aeon table), and **My Results** lists a combined sample once, as e.g. `P1 (2 slides)`
- A slide with no detectable tissue is left out of its sample, with a warning

---

## Understanding Your Results

**Slide Masks:**
Visual representation of tissue segmentation showing analyzed regions

**Cancer Subtype Predictions:**
- Uses **Aeon foundation model** for cancer type classification
- Confidence scores range 0-1 (higher = more confident)
- Displays top predicted subtypes with OncoTree codes

**Biomarker Predictions:**
- Uses **Paladin model** for biomarker inference
- Each cancer subtype has its own panel of biomarkers
- **Prob. Present** (0-1) is the predicted probability that the alteration is present
- **Paladin Biomarker Weights** chooses which models predict that panel:
  - **Pan-cancer (ATS)** (default): one model per biomarker, trained jointly across 41 cancer types
  - **Subtype-specific**: the original models, one per cancer subtype and biomarker
  - The panel is the same either way. Subtypes the pan-cancer models don't cover (AASTR, ASTR, GB, MFH, THPA) always use subtype-specific models.
  - The **Weights** column in the results shows which models produced each prediction

**OncoTree Codes:**
Standardized cancer classification system (e.g., LUAD = Lung Adenocarcinoma, BRCA = Breast Invasive Carcinoma). Learn more at [oncotree.mskcc.org](https://oncotree.mskcc.org/)

---

## Processing Information

**Expected Processing Time:**
- Single slide: 5-15 minutes (depending on slide size)
- Multiple slides: Processed one sample at a time
- Tissue masks appear as each sample finishes; the result tables appear when the whole run is done

**Hardware:**
- Running on GPU-accelerated infrastructure
- Models: CTransPath, Optimus, Aeon (subtype), Paladin (biomarker)
- Background model loading may occur on first use

**Sharing the GPU (public Space):**
- Analyses run one at a time on the GPU; if others are ahead you'll see your place in the queue and an estimated wait
- Cached results (e.g. the example TCGA slides) return immediately without waiting
- **Cancel** stops your analysis; closing the tab does too
- Limits: up to 10 slides per run, 90 min of GPU time per run, 45 min per sample, one GPU analysis per user at a time
- Larger batches: use the Mosaic command line or Docker image

---

## CSV Batch Upload Format

A settings CSV fills the per-slide settings table. Upload your slides first, then the CSV.

**Columns:**

| Column | Required | Valid Values | Default |
|--------|----------|--------------|---------|
| `Slide` | ✅ Yes | Filename matching an uploaded slide (e.g., `slide1.svs`) | — |
| `Site Type` | ✅ Yes | `Primary`, `Metastatic` | `Primary` if invalid |
| `Sex` | When subtype is `Unknown` | `Male`, `Female` | blank |
| `Tissue Site` | No | Any valid anatomical site (see dropdown), or `Unknown` | `Unknown` |
| `Cancer Subtype` | No | OncoTree code (e.g., `LUAD`) or display name, or `Unknown` | `Unknown` (auto-inferred by Aeon) |
| `Segmentation Config` | No | `Biopsy`, `Resection`, `TCGA` | `Biopsy` |
| `Sample ID` | No | Any text; rows with the same Sample ID are combined into one sample | the file name without extension (its own sample) |

**Example:**
```
Slide,Site Type,Sex,Tissue Site,Cancer Subtype,Segmentation Config,Sample ID
slide1.svs,Primary,Female,Breast,Unknown,Resection,P1
slide2.svs,Primary,Female,Breast,Unknown,Resection,P1
slide3.tif,Metastatic,Male,Lung,LUAD,Biopsy,P2
```
(`slide1` and `slide2` are analyzed together as sample `P1`.)

**Notes:**
- The CSV file itself can have any name (e.g., `my_batch.csv`, `settings.csv`)
- `Slide` values must exactly match the filenames of slides uploaded in the same session
- Omitting `Cancer Subtype` (or using `Unknown`) lets the Aeon model infer the subtype automatically
- Omitting optional columns entirely is allowed — defaults are applied automatically
- Invalid values are corrected with a warning that names them: `Site Type` and `Segmentation Config` fall back to their defaults, `Tissue Site` and `Cancer Subtype` become `Unknown`, and an unrecognised `Sex` is left blank

---

## TCGA Slide Fetching

**Supported ID Formats:**
- **UUID**: 36-character identifier (e.g., `9c960533-ce6d-4a77-9227-eb974710a607`)
- **TCGA Barcode**: Standard TCGA format (e.g., `TCGA-E2-A1LS-01Z-00-DX1`)

**Example Slide IDs (Public Access, with Paladin biomarker models):**
| ID | Cancer Type |
|----|-------------|
| `TCGA-86-8074-01Z-00-DX1` | Lung Adenocarcinoma (LUAD) |
| `TCGA-AZ-4313-01Z-00-DX1` | Colon Adenocarcinoma (COAD) |
| `TCGA-EJ-7123-01Z-00-DX1` | Prostate Adenocarcinoma (PRAD) |
| `TCGA-G2-A2ES-01Z-00-DX1` | Bladder Urothelial Carcinoma (BLCA) |
| `TCGA-HU-A4GJ-01Z-00-DX1` | Stomach Adenocarcinoma (STAD) |
| `TCGA-EY-A1GK-01Z-00-DX1` | Endometrial Carcinoma (UCEC) |

**How It Works:**
1. Slides are downloaded from the GDC (Genomic Data Commons) API
2. Downloaded slides are cached locally to avoid re-downloading
3. Clinical metadata (sex, tissue site, cancer subtype) is extracted and pre-filled

**Authentication:**
- Public TCGA slides can be fetched without authentication
- Controlled-access data requires a GDC token (set via `GDC_TOKEN` environment variable)

**Cache Location:**
- Default: `~/.cache/mosaic/tcga_slides/`
- Override with `MOSAIC_TCGA_CACHE_DIR` environment variable

---

## Important Limitations

**Research Use Only:**
This tool is for academic research and non-commercial use only and is not approved for clinical diagnosis. Its use, models and outputs are subject to the [MSK Terms of Use](https://raylim-mosaic.hf.space/terms).

**Model Limitations:**
- Predictions are probabilistic and may contain errors
- Performance varies by tissue type and slide quality
- Best results with standard H&E staining protocols
- Not validated for all rare cancer subtypes

**Quality Requirements:**
- Slides should have clear H&E staining
- Adequate tissue present (not mostly blank)
- Standard microscopy resolution

---

## Models & Technical Details

**Models Used:**
- **[CTransPath](https://github.com/Xiyue-Wang/TransPath)**: Used for filtering marker tiles (not the main analysis model)
- **[Optimus-0](https://huggingface.co/bioptimus/H-optimus-0)**: Pathology foundation model, image-only (main feature extraction)
- **Aeon**: Cancer subtype classification
- **Paladin**: Biomarker prediction

**Learn More:**
- [Mosaic GitHub Repository](https://github.com/pathology-data-mining/mosaic)

---

## Login & User Storage
"""
            )

            if IS_HF_SPACES:
                gr.Markdown(
                    """
**Logging In:**
- Click **Sign in with HuggingFace** at the top of the page to sign in with your HuggingFace account
- Login uses HuggingFace OAuth — you will be redirected to HuggingFace to authorize access
- After logging in, the page reloads and unlocks additional features

**Features Available After Login:**
- **My Files** tab: View, download, and delete your previously uploaded slides
- **My Results** tab: View, download, and delete your past analysis results
- **Storage Usage**: See how much of your storage quota is used
- **Re-analyze Existing Slides**: Select a previously uploaded slide from the dropdown without re-uploading
"""
                )
            else:
                gr.Markdown(
                    """
**Local Mode:**
- Login is not required — all user storage features are available automatically
- Files are stored under a debug username (`local_user`) in a temporary directory

**User Storage Features:**
- **My Files** tab: View, download, and delete your previously uploaded slides
- **My Results** tab: View, download, and delete your past analysis results
- **Storage Usage**: See how much of your storage quota is used
- **Re-analyze Existing Slides**: Select a previously uploaded slide from the dropdown without re-uploading
"""
                )

            gr.Markdown(
                """
---

## Troubleshooting

**Common Issues:**
- **"Sex is required"**: Select Male or Female, or set the Cancer Subtype if known
- **Slow processing**: Large slides take longer; if others are ahead of you, the progress bar shows your place in the queue
- **Upload failed**: Check file format (.svs, .tiff, .tif only) and that the file is a readable whole-slide image
- **"The settings don't match the uploaded slides"**: the Slide column of a settings CSV must name each uploaded file
- **No results**: Ensure slide contains sufficient tissue
            """
            )

        with gr.Row():
            with gr.Column():
                # Input mode selection
                input_mode = gr.Radio(
                    choices=["Upload Files", "Fetch from TCGA"],
                    value="Upload Files",
                    label="Input Mode",
                    info="Choose how to provide the slide",
                )

                # File upload component (visible by default)
                input_slides = gr.File(
                    label="Upload H&E Whole Slide Image (SVS or TIFF format)",
                    file_types=[".svs", ".tiff", ".tif"],
                    file_count="multiple",
                    elem_id="slide-upload",
                )

                # Storage usage indicator (shown for logged-in users or local mode)
                # Initially visible in local mode, hidden on HF Spaces until login
                storage_usage_warning = gr.Markdown(visible=not IS_HF_SPACES)

                # Analyze Existing File option (shown for logged-in users or local mode)
                # Initially visible in local mode, hidden on HF Spaces until login
                with gr.Row(visible=not IS_HF_SPACES) as existing_file_row:
                    gr.Markdown("**Or select an existing slide:**")
                    existing_slides_dropdown = gr.Dropdown(
                        label="Previously Uploaded Slides",
                        choices=[],
                        value=None,
                        interactive=True,
                        multiselect=True,
                        info="Select one or more slides you've already uploaded to re-analyze",
                    )
                    refresh_existing_btn = gr.Button(
                        "🔄 Refresh List", size="sm", variant="secondary"
                    )

                # TCGA fetch components (hidden by default)
                with gr.Group(visible=False) as tcga_input_group:
                    tcga_id_input = gr.Textbox(
                        value="",  # optional for API callers (upload mode)
                        label="TCGA Slide ID",
                        placeholder="Enter UUID or TCGA barcode",
                        info="Supports UUID format or TCGA barcode format",
                    )
                    tcga_examples = gr.Examples(
                        examples=[
                            ["TCGA-86-8074-01Z-00-DX1"],  # LUAD (Lung)
                            ["TCGA-AZ-4313-01Z-00-DX1"],  # COAD (Colon)
                            ["TCGA-EJ-7123-01Z-00-DX1"],  # PRAD (Prostate)
                            ["TCGA-G2-A2ES-01Z-00-DX1"],  # BLCA (Bladder)
                            ["TCGA-HU-A4GJ-01Z-00-DX1"],  # STAD (Stomach)
                            ["TCGA-EY-A1GK-01Z-00-DX1"],  # UCEC (Endometrial)
                        ],
                        inputs=tcga_id_input,
                        label="Example TCGA Slide IDs (click to use)",
                    )
                    with gr.Row():
                        fetch_button = gr.Button("Fetch Slide", variant="primary")
                    tcga_status = gr.Textbox(
                        label="Fetch Status",
                        interactive=False,
                        visible=False,
                    )

                # State to track fetched slide path
                tcga_slide_path_state = gr.State(None)
                # Which slide the dropdown settings were set for (None: nobody's
                # yet). Settings chosen on an empty form apply to the next
                # upload; settings of another slide are reset.
                settings_owner_state = gr.State(None)

                site_dropdown = gr.Dropdown(
                    choices=["Primary", "Metastatic"],
                    label="Site Type",
                    value="Primary",
                    info="Primary tumor or metastatic site - affects biomarker interpretation",
                )
                sex_dropdown = gr.Dropdown(
                    choices=SEX_OPTIONS,
                    label="Sex",
                    value=None,
                    info="Patient biological sex; required when Cancer Subtype is Unknown (used by Aeon)",
                )
                tissue_site_dropdown = gr.Dropdown(
                    choices=get_tissue_sites(),
                    label="Tissue Site",
                    value="Unknown",
                    info="Anatomical location of the tissue sample (if known)",
                )
                cancer_subtype_dropdown = gr.Dropdown(
                    choices=[name for name in _pipeline.cancer_subtype_name_map.keys()],
                    label="Cancer Subtype",
                    value="Unknown",
                    info="Leave as 'Unknown' for automatic inference using the Aeon model",
                )
                # TODO: Enable IHC subtype dropdown in future work
                # ihc_subtype_dropdown = gr.Dropdown(
                #     choices=IHC_SUBTYPES,
                #     label="IHC Subtype (if applicable)",
                #     value="",
                #     visible=False,
                # )
                ihc_subtype_dropdown = gr.State("")  # Placeholder state for now
                seg_config_dropdown = gr.Dropdown(
                    choices=["Biopsy", "Resection", "TCGA"],
                    label="Segmentation Config",
                    value="Biopsy",
                    info="Biopsy: small samples | Resection: surgical specimens | TCGA: TCGA-compatible slides",
                )
                paladin_weights_radio = gr.Radio(
                    choices=[
                        (label, value)
                        for value, label in PALADIN_WEIGHTS_LABELS.items()
                    ],
                    value=DEFAULT_PALADIN_WEIGHTS,
                    label="Paladin Biomarker Weights",
                    info="Pan-cancer (default): one model per biomarker, trained "
                    "across 41 cancer types. Subtype-specific: the original "
                    "per-subtype models.",
                )
                with gr.Row():
                    settings_input = gr.Dataframe(
                        headers=SETTINGS_COLUMNS,
                        label=(
                            "Per-slide settings: edit a cell to change one slide; "
                            "changing a dropdown above sets that column for all slides"
                        ),
                        datatype=["str"] * len(SETTINGS_COLUMNS),
                        wrap=True,
                        visible=False,
                        interactive=True,
                        static_columns="Slide",
                        # Slide, Site Type, Sex, Tissue Site, Cancer Subtype,
                        # Segmentation Config, Sample ID
                        column_widths=[
                            "16%",
                            "15%",
                            "11%",
                            "12%",
                            "14%",
                            "18%",
                            "14%",
                        ],
                        elem_id="settings-table",
                    )

                with gr.Row():
                    settings_csv = gr.File(
                        file_types=[".csv"],
                        label="Upload Settings CSV",
                        visible=False,
                        elem_id="settings-csv",
                    )

                with gr.Row():
                    clear_button = gr.Button("Clear")
                    analyze_button = gr.Button("Analyze", variant="primary")
                    cancel_button = gr.Button("Cancel", variant="stop", visible=False)
            with gr.Column():
                gr.Markdown(
                    """
                    **Tissue Segmentation Masks**: Cyan outlines show detected tissue regions. Red fill indicates tissue area.
                    """
                )
                slide_masks = gr.Gallery(
                    label="Slide Masks (tissue segmentation)",
                    columns=3,
                    object_fit="contain",
                    height="auto",
                )
                aeon_output_table = gr.Dataframe(
                    headers=["Cancer Subtype", "Slide Name"],
                    label="Aeon — Cancer Subtype Predictions",
                    datatype=["str", "number"],
                    column_widths=["60%", "40%"],
                    wrap=True,
                    visible=False,
                    elem_id="aeon-results-table",
                )
                aeon_note = gr.Markdown(_pipeline.AEON_NOTE, visible=False)
                aeon_download_button = gr.DownloadButton(
                    "Download Aeon Results as CSV",
                    label="Download Aeon Results",
                    visible=False,
                )
                paladin_output_table = gr.Dataframe(
                    headers=PALADIN_COLUMNS,
                    label="Paladin — Biomarker Predictions",
                    # Explicit datatype per column is required: without it
                    # Gradio's table freezes the browser after results arrive.
                    datatype=["str", "str", "str", "number", "str"],
                    column_widths=["24%", "12%", "28%", "16%", "20%"],
                    max_height=900,
                    wrap=True,
                    elem_id="paladin-results-table",
                )
                paladin_note = gr.Markdown(_pipeline.PALADIN_NOTE, visible=False)
                paladin_download_button = gr.DownloadButton(
                    "Download Paladin Results as CSV",
                    label="Download Paladin Results",
                    visible=False,
                )

        def get_settings(
            files, site_type, sex, tissue_site, cancer_subtype, seg_config
        ):
            """Generate initial settings DataFrame from uploaded files and dropdown values."""
            if files is None:
                return pd.DataFrame()
            settings = []
            for file in files:
                filename = file.name if hasattr(file, "name") else file
                slide_name = filename.split("/")[-1]
                settings.append(
                    [
                        slide_name,
                        site_type,
                        sex if sex is not None else "",
                        tissue_site,
                        cancer_subtype,
                        seg_config,
                        Path(slide_name).stem,
                    ]
                )
            df = pd.DataFrame(settings, columns=SETTINGS_COLUMNS)
            df["Sample ID"] = default_sample_ids(list(df["Slide"]))
            return df

        def update_settings_column(settings_df, column_name, new_value):
            """Update a specific column in the settings DataFrame."""
            if settings_df is None or len(settings_df) == 0:
                return settings_df
            # Create a copy to avoid modifying the original
            updated_df = settings_df.copy()
            # Convert None to empty string for display (especially for Sex column)
            if new_value is None:
                new_value = ""
            # Convert legacy "Unknown" sex values to empty string
            if column_name == "Sex" and new_value == "Unknown":
                new_value = ""
            updated_df[column_name] = new_value
            return updated_df

        # Results and slide-specific settings belong to one slide. Reset them
        # whenever the slide changes (new upload, stored slide, TCGA fetch, mode
        # switch, Clear) so a new slide is never shown next to, or analyzed
        # with, the previous slide's results and pre-filled settings.
        result_outputs = [
            slide_masks,
            aeon_output_table,
            aeon_note,
            aeon_download_button,
            paladin_output_table,
            paladin_note,
            paladin_download_button,
        ]
        slide_setting_outputs = [
            site_dropdown,
            sex_dropdown,
            tissue_site_dropdown,
            cancer_subtype_dropdown,
            seg_config_dropdown,
        ]

        def cleared_results():
            return (
                None,  # slide_masks
                gr.update(visible=False),  # aeon_output_table
                gr.update(visible=False),  # aeon_note
                gr.update(visible=False),  # aeon_download_button
                empty_paladin_table(),  # paladin_output_table (kept visible)
                gr.update(visible=False),  # paladin_note
                gr.update(visible=False),  # paladin_download_button
            )

        def default_slide_settings():
            return ("Primary", None, "Unknown", "Unknown", "Biopsy")

        # Handle input mode switching
        @input_mode.change(
            inputs=[input_mode],
            outputs=[
                input_slides,
                tcga_input_group,
                settings_input,
                settings_csv,
                existing_file_row,
                tcga_slide_path_state,
                tcga_status,
                settings_owner_state,
                *result_outputs,
                *slide_setting_outputs,
            ],
        )
        def switch_input_mode(mode):
            """Switch between file upload and TCGA fetch modes."""
            upload = mode == "Upload Files"
            return (
                gr.File(visible=upload),
                gr.Group(visible=not upload),
                gr.Dataframe(visible=False),
                gr.File(visible=False),
                gr.Row(visible=upload),  # existing files row: upload mode only
                None,  # tcga_slide_path_state: no fetched slide in the new mode
                gr.Textbox(visible=False),  # tcga_status
                None,  # settings_owner_state
                *cleared_results(),
                *default_slide_settings(),
            )

        # Load storage usage and show warnings
        def load_storage_usage(
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Load and display storage usage with warnings."""
            from mosaic.ui.user_tabs import _get_username

            username, is_local = _get_username(request, profile, session_id)

            if not username:
                # Not logged in on HF Spaces - hide storage info
                return gr.Markdown(visible=False), gr.Row(visible=False)

            try:
                from mosaic.user_storage import get_storage_usage

                usage = get_storage_usage(username)
                quota_gb = usage.quota_bytes / (1024**3)
                used_gb = usage.total_bytes / (1024**3)
                percent = (
                    (usage.total_bytes / usage.quota_bytes * 100)
                    if usage.quota_bytes > 0
                    else 0
                )

                mode_indicator = " 🔧 [Local Debug]" if is_local else ""

                # Build warning message
                if percent >= 100:
                    warning_md = (
                        f"⛔ **Storage quota exceeded!** {used_gb:.2f} GB / {quota_gb:.0f} GB "
                        f"({percent:.0f}%){mode_indicator}\n\n"
                        f"Delete old files from the **My Files** tab before uploading."
                    )
                    warning_color = "red"
                elif percent >= 80:
                    warning_md = (
                        f"⚠️ **Storage nearly full:** {used_gb:.2f} GB / {quota_gb:.0f} GB "
                        f"({percent:.0f}%){mode_indicator}\n\n"
                        f"Consider deleting old files from the **My Files** tab."
                    )
                    warning_color = "orange"
                else:
                    warning_md = (
                        f"💾 **Storage:** {used_gb:.2f} GB / {quota_gb:.0f} GB "
                        f"({percent:.0f}%) | {usage.file_count} files{mode_indicator}"
                    )
                    warning_color = "gray"

                return gr.Markdown(value=warning_md, visible=True), gr.Row(visible=True)

            except Exception as e:
                logger.error(f"Failed to load storage usage: {e}")
                return gr.Markdown(visible=False), gr.Row(visible=False)

        # Load list of existing slides for re-analysis
        def load_existing_slides(
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Load dropdown with user's existing slides."""
            from mosaic.ui.user_tabs import _get_username

            username, _ = _get_username(request, profile, session_id)

            if not username:
                return gr.Dropdown(choices=[], value=None)

            try:
                from mosaic.user_storage import list_user_slides

                slides = list_user_slides(username)

                if not slides:
                    return gr.Dropdown(
                        choices=[], value=None, info="No slides uploaded yet"
                    )

                # Create dropdown choices: display name → slide_id
                # Newest first, with the upload time: the same file name is
                # often uploaded more than once.
                slides = sorted(slides, key=lambda sl: sl.upload_time, reverse=True)
                choices = [
                    (
                        f"{slide.original_filename} · "
                        f"{slide.upload_time[:16].replace('T', ' ')} · "
                        f"{slide.size_bytes / (1024**2):.1f} MB",
                        slide.slide_id,
                    )
                    for slide in slides
                ]

                return gr.Dropdown(
                    choices=choices,
                    value=None,
                    info=f"{len(slides)} slide(s) available for re-analysis",
                )

            except Exception as e:
                logger.error(f"Failed to load existing slides: {e}")
                return gr.Dropdown(choices=[], value=None)

        # Handle slide upload and save to user storage
        def handle_slide_upload(
            files,
            slide_ids,
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Save uploaded slides to user storage and track slide IDs."""
            if not files:
                return gr.skip(), slide_ids or {}

            # Determine username via OAuthProfile (primary) or request (fallback)
            from mosaic.ui.user_tabs import _get_username

            username, _ = _get_username(request, profile, session_id)
            if not username:
                return gr.skip(), slide_ids or {}

            try:
                from mosaic.user_storage import save_uploaded_slide

                new_slide_ids = slide_ids.copy() if slide_ids else {}

                for file in files:
                    try:
                        path = file.name if hasattr(file, "name") else str(file)
                        error = slide_read_error(path)
                        if error:
                            # Don't store unreadable files; analysis reports it.
                            gr.Warning(error)
                            continue
                        # Save slide to user storage
                        slide_id, _ = save_uploaded_slide(username, file)

                        # Track mapping from filename to slide_id
                        filename = (
                            Path(file.name).name if hasattr(file, "name") else str(file)
                        )
                        new_slide_ids[filename] = slide_id

                        logger.info(
                            f"Saved slide {filename} with ID {slide_id} for user {username}"
                        )
                    except Exception as e:
                        # Best effort - don't fail upload if storage fails
                        logger.warning(
                            f"Failed to save slide {file} to user storage: {e}"
                        )

                return gr.skip(), new_slide_ids

            except Exception as e:
                logger.error(f"Error in slide upload handler: {e}")
                # Don't fail the upload, just log the error
                return gr.skip(), slide_ids or {}

        # Handle TCGA slide fetch
        def fetch_tcga_slide(tcga_id, seg_config, progress=gr.Progress()):
            """Fetch a slide from TCGA and pre-fill metadata."""
            if not tcga_id or not tcga_id.strip():
                raise gr.Error("Please enter a TCGA slide ID (UUID or barcode).")

            try:
                # Validate ID format first
                tcga_id = validate_slide_id(tcga_id)
                progress(0.1, desc="Validating slide ID...")

                # Determine file UUID for HF download
                from mosaic.tcga import is_valid_uuid, query_slide_uuid

                if is_valid_uuid(tcga_id):
                    file_uuid = tcga_id
                else:
                    # For barcodes, we need to query first to get UUID
                    file_uuid = query_slide_uuid(tcga_id)

                # Try to download cached results from HF Dataset (on demand)
                try:
                    download_results_from_hf(file_uuid)
                except Exception as e:
                    logger.warning(
                        f"Failed to download HF cache for {file_uuid}: {e}. "
                        f"Will analyze from scratch if no local cache exists."
                    )

                # Get tissue sites for metadata mapping
                tissue_sites = get_tissue_sites()

                # Fetch the slide (will use cache if available)
                progress(
                    0.2,
                    desc="Fetching slide from TCGA (this may take a while for large files)...",
                )

                def update_progress(downloaded, total):
                    if total > 0:
                        pct = 0.2 + (downloaded / total) * 0.7
                        size_mb = downloaded / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        progress(
                            pct, desc=f"Downloading: {size_mb:.1f} / {total_mb:.1f} MB"
                        )

                slide_path, file_uuid = fetch_slide(
                    tcga_id,
                    progress_callback=update_progress,
                )

                # Check if metadata is cached
                from mosaic.tcga import load_metadata_cache

                cached_metadata = load_metadata_cache(file_uuid)
                if cached_metadata is not None:
                    progress(0.9, desc="Loading cached metadata...")
                else:
                    progress(0.9, desc="Extracting metadata from TCGA...")

                # Get case metadata and convert to Mosaic values
                metadata = get_case_metadata(file_uuid, tissue_sites)

                progress(1.0, desc="Slide fetched successfully!")

                # Determine cancer subtype display value
                cancer_subtype_value = "Unknown"
                if metadata.cancer_subtype and metadata.cancer_subtype != "Unknown":
                    # Try to find the display name in the map
                    if (
                        metadata.cancer_subtype
                        in _pipeline.reversed_cancer_subtype_name_map
                    ):
                        cancer_subtype_value = (
                            _pipeline.reversed_cancer_subtype_name_map[
                                metadata.cancer_subtype
                            ]
                        )
                    else:
                        # Code not in map - keep as Unknown, log warning
                        logger.warning(
                            f"Cancer subtype code '{metadata.cancer_subtype}' not found in "
                            "available subtypes. Using 'Unknown'."
                        )

                status_msg = f"Slide fetched: {metadata.filename or slide_path.name}"
                if metadata.sex or metadata.tissue_site != "Unknown":
                    status_msg += f"\nPre-filled: Sex={metadata.sex or 'N/A'}, Site={metadata.tissue_site}, Subtype={cancer_subtype_value}"
                status_msg += (
                    "\nSegmentation Config: TCGA (auto-selected for TCGA slides)"
                )

                return (
                    # Full barcode of the fetched slide, so the ID box matches
                    # it even if a UUID or short barcode was typed.
                    slide_path.name.split(".")[0],  # tcga_id_input
                    f"tcga:{slide_path}",  # settings_owner_state
                    str(slide_path),  # tcga_slide_path_state
                    metadata.site_type or "Primary",  # site_dropdown
                    metadata.sex,  # sex_dropdown
                    metadata.tissue_site or "Unknown",  # tissue_site_dropdown
                    cancer_subtype_value,  # cancer_subtype_dropdown
                    "TCGA",  # seg_config_dropdown - Auto-select TCGA config for TCGA slides
                    gr.Textbox(value=status_msg, visible=True),  # tcga_status
                    gr.Dataframe(value=None, visible=False),  # settings_input
                    gr.File(visible=False),  # settings_csv
                    *cleared_results(),  # previous slide's results
                )

            except GDCInvalidIDError as e:
                raise gr.Error(str(e))
            except GDCNotFoundError as e:
                raise gr.Error(str(e))
            except GDCAccessDeniedError as e:
                raise gr.Error(str(e))
            except GDCNetworkError as e:
                raise gr.Error(
                    "Could not download the slide from the GDC (the TCGA data "
                    f"server): {e}. The GDC may be having trouble; try again in "
                    "a few minutes."
                )
            except GDCError as e:
                raise gr.Error(f"Error fetching slide: {e}")
            except Exception as e:
                logger.exception("Unexpected error fetching TCGA slide")
                raise gr.Error(f"Unexpected error: {e}")

        fetch_event_kwargs = dict(
            fn=fetch_tcga_slide,
            inputs=[tcga_id_input, seg_config_dropdown],
            outputs=[
                tcga_id_input,
                settings_owner_state,
                tcga_slide_path_state,
                site_dropdown,
                sex_dropdown,
                tissue_site_dropdown,
                cancer_subtype_dropdown,
                seg_config_dropdown,  # Include seg_config_dropdown to auto-select TCGA
                tcga_status,
                settings_input,
                settings_csv,
                *result_outputs,
            ],
            # Fetching is network-bound, not GPU-bound: with the default limit
            # (1 on a T4) one slow GDC download blocked every user's fetch.
            # Downloads of the same slide are serialized in tcga.py.
            concurrency_limit=TCGA_FETCH_CONCURRENCY,
            concurrency_id="tcga_fetch",
        )
        # The button and Enter in the ID box are one event, so a second
        # request waits for the first and the last one wins (as separate
        # events, a slow earlier fetch could land last and look current).
        fetch_event = gr.on(
            [fetch_button.click, tcga_id_input.submit],
            **fetch_event_kwargs,
            trigger_mode="always_last",
        )

        # Clicking an example fetches it right away: a separate Fetch click was
        # easy to forget, leaving the previous slide to be analyzed.
        def fetch_tcga_example(example, seg_config, progress=gr.Progress()):
            _, (tcga_id,) = example
            _, *outputs = fetch_tcga_slide(tcga_id, seg_config, progress)
            # Leave the ID box alone: the click already put this example's
            # barcode there, and a later click may have replaced it since.
            # Writing it back let an earlier fetch make its slide look
            # current, so Analyze ran it while the last click was pending.
            return gr.skip(), *outputs

        # The fetch reads the clicked example, not the ID box, and runs for the
        # last click: chained to the box with the default trigger_mode, a click
        # during a running fetch was dropped, and that fetch then wrote its own
        # ID back into the box.
        example_fetch_event = tcga_examples.dataset.click(
            **{
                **fetch_event_kwargs,
                "fn": fetch_tcga_example,
                "inputs": [tcga_examples.dataset, seg_config_dropdown],
            },
            trigger_mode="always_last",
        )

        # A fetch that lands after the user has moved on (switched to Upload,
        # uploaded or picked slides, or cleared) would fill the form with the
        # TCGA slide's settings, and Analyze would then run the user's own
        # slides with them. Moving on cancels any fetch still in progress.
        fetch_events = [fetch_event, example_fetch_event]
        input_mode.change(None, cancels=fetch_events)
        input_slides.upload(None, cancels=fetch_events)
        existing_slides_dropdown.change(None, cancels=fetch_events)
        clear_button.click(None, cancels=fetch_events)

        # Hidden textbox that carries the localStorage session ID into
        # every Gradio event handler that needs the visitor's identity.
        # On HF Spaces the js= parameter on demo.load() fills this from
        # localStorage; locally it stays empty and _get_username() falls
        # back to LOCAL_DEBUG_USERNAME.
        session_id_input = gr.Textbox(visible=False, elem_id="session_id_input")
        # Hidden flag set to "1" only by the demo.load js= parameter.
        # On WebSocket reconnections JS doesn't re-run, so this stays
        # at its default "".  The Python handler uses it to detect
        # reconnections and return gr.skip() to preserve UI state.
        _js_ran_flag = gr.Textbox(visible=False, value="")

        # Handle file uploads - regenerate entire settings table
        # Save uploaded slides to user storage (HF Spaces only)
        input_slides.upload(
            handle_slide_upload,
            inputs=[input_slides, slide_ids_state, session_id_input],
            outputs=[input_slides, slide_ids_state],
        ).then(
            # Refresh storage usage after upload
            load_storage_usage,
            inputs=[session_id_input],
            outputs=[storage_usage_warning, existing_file_row],
        ).then(
            # Refresh existing slides list after upload
            load_existing_slides,
            inputs=[session_id_input],
            outputs=[existing_slides_dropdown],
        )

        # Refresh existing slides dropdown
        refresh_existing_btn.click(
            load_existing_slides,
            inputs=[session_id_input],
            outputs=[existing_slides_dropdown],
        )

        # Handle selection of existing slide(s) for re-analysis
        def select_existing_slide(
            slide_ids,
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """When user selects existing slide(s), load them for analysis.

            Args:
                slide_ids: Single slide_id (str) or list of slide_ids (multiselect)
                session_id: Server-side session ID from localStorage
                request: Gradio request object
                profile: OAuthProfile for HF Spaces login

            Returns:
                gr.File update with selected slide(s)
            """
            if not slide_ids:
                return gr.skip()

            # Handle both single selection and multiselect
            if isinstance(slide_ids, str):
                slide_ids = [slide_ids]

            from mosaic.ui.user_tabs import _get_username

            username, _ = _get_username(request, profile, session_id)
            if not username:
                return gr.skip()

            try:
                from mosaic.user_storage import get_slide_path, _load_slide_metadata

                metadata = _load_slide_metadata(username)
                slide_paths = []

                for slide_id in slide_ids:
                    slide_path = get_slide_path(username, slide_id)
                    if slide_path is None:
                        logger.warning(
                            f"Slide {slide_id} not found for user {username}"
                        )
                        continue

                    # Create a symlink with the original filename so the File
                    # component displays the real name instead of the UUID storage name
                    if slide_id in metadata:
                        original_name = metadata[slide_id].original_filename
                        if slide_path.name != original_name:
                            tmp_dir = Path(tempfile.mkdtemp(prefix="mosaic_slide_"))
                            symlink_path = tmp_dir / original_name
                            symlink_path.symlink_to(slide_path)
                            slide_paths.append(str(symlink_path))
                        else:
                            slide_paths.append(str(slide_path))
                    else:
                        slide_paths.append(str(slide_path))

                if not slide_paths:
                    return gr.skip()

                return gr.File(value=slide_paths)

            except Exception as e:
                logger.error(f"Failed to load existing slides {slide_ids}: {e}")
                return gr.skip()

        existing_slides_dropdown.change(
            select_existing_slide,
            inputs=[existing_slides_dropdown, session_id_input],
            outputs=[input_slides],
        )

        @input_slides.change(
            inputs=[
                input_slides,
                site_dropdown,
                sex_dropdown,
                tissue_site_dropdown,
                cancer_subtype_dropdown,
                ihc_subtype_dropdown,
                seg_config_dropdown,
                settings_owner_state,
                settings_input,
            ],
            outputs=[
                settings_input,
                settings_csv,
                ihc_subtype_dropdown,
                settings_owner_state,
                *slide_setting_outputs,
                *result_outputs,
            ],
        )
        def update_files(
            files,
            site_type,
            sex,
            tissue_site,
            cancer_subtype,
            ihc_subtype,
            seg_config,
            settings_owner=None,
            previous_settings=None,
        ):
            """Handle file upload - rebuild the settings table.

            Slides added to or removed from the list keep the other slides'
            rows (per-slide values, Sample IDs), and new slides get the
            current dropdown values. Settings that belong to other slides
            entirely (a fetched TCGA slide's pre-filled subtype, or an
            unrelated upload) are reset to the defaults; settings chosen on an
            empty form are kept. Results are cleared either way.
            """
            # has_ihc = "Breast" in cancer_subtype  # TODO: Enable when IHC dropdown is active
            owner = (
                "files:" + "|".join(sorted(Path(_file_path(f)).name for f in files))
                if files
                else None
            )
            previous_slides = (
                set(settings_owner[len("files:") :].split("|"))
                if settings_owner and settings_owner.startswith("files:")
                else set()
            )
            names = {Path(_file_path(f)).name for f in files or []}
            continuing = bool(previous_slides & names)
            if (
                settings_owner is not None
                and settings_owner != owner
                and not continuing
            ):
                site_type, sex, tissue_site, cancer_subtype, seg_config = (
                    default_slide_settings()
                )
            settings = (site_type, sex, tissue_site, cancer_subtype, seg_config)
            reset = (owner, *settings, *cleared_results())
            if not files:
                return None, None, "", *reset  # Return empty string for State component
            settings_df = get_settings(
                files,
                site_type,
                sex,
                tissue_site,
                cancer_subtype,
                seg_config,
            )
            if continuing and isinstance(previous_settings, pd.DataFrame):
                settings_df = keep_settings_for_slides(previous_settings, settings_df)
                if len(settings_df) == 1:
                    # One slide: the table is hidden and the dropdowns are its
                    # settings, so show the kept row there.
                    row = settings_df.iloc[0]
                    site_type, sex, tissue_site, cancer_subtype, seg_config = (
                        row["Site Type"],
                        row["Sex"] or None,
                        row["Tissue Site"],
                        row["Cancer Subtype"],
                        row["Segmentation Config"],
                    )
                    settings = (site_type, sex, tissue_site, cancer_subtype, seg_config)
                    reset = (owner, *settings, *cleared_results())
            # if settings_df is not None:
            #     has_ihc = any("Breast" in cs for cs in settings_df["Cancer Subtype"])
            visible = files and len(files) > 1
            return (
                gr.Dataframe(value=settings_df, visible=visible),
                gr.File(visible=visible),
                "",  # Return empty string for State component
                *reset,
            )

        def _file_path(f):
            return f.name if hasattr(f, "name") else str(f)

        # Handle individual dropdown changes - only update the relevant column
        @site_dropdown.change(
            inputs=[settings_input, site_dropdown],
            outputs=[settings_input],
        )
        def update_site_type(settings_df, site_type):
            """Update Site Type column when dropdown changes."""
            if settings_df is None or len(settings_df) == 0:
                return settings_df
            updated_df = update_settings_column(settings_df, "Site Type", site_type)
            return gr.Dataframe(value=updated_df)

        @sex_dropdown.change(
            inputs=[settings_input, sex_dropdown],
            outputs=[settings_input],
        )
        def update_sex(settings_df, sex):
            """Update Sex column when dropdown changes."""
            if settings_df is None or len(settings_df) == 0:
                return settings_df
            updated_df = update_settings_column(settings_df, "Sex", sex)
            return gr.Dataframe(value=updated_df)

        @tissue_site_dropdown.change(
            inputs=[settings_input, tissue_site_dropdown],
            outputs=[settings_input],
        )
        def update_tissue_site(settings_df, tissue_site):
            """Update Tissue Site column when dropdown changes."""
            if settings_df is None or len(settings_df) == 0:
                return settings_df
            updated_df = update_settings_column(settings_df, "Tissue Site", tissue_site)
            return gr.Dataframe(value=updated_df)

        @cancer_subtype_dropdown.change(
            inputs=[settings_input, cancer_subtype_dropdown],
            outputs=[settings_input, ihc_subtype_dropdown],
        )
        def update_cancer_subtype(settings_df, cancer_subtype):
            """Update Cancer Subtype column when dropdown changes."""
            # has_ihc = "Breast" in cancer_subtype  # TODO: Enable when IHC dropdown is active
            if settings_df is None or len(settings_df) == 0:
                return settings_df, ""  # Return empty string for State component
            updated_df = update_settings_column(
                settings_df, "Cancer Subtype", cancer_subtype
            )
            return (
                gr.Dataframe(value=updated_df),
                "",
            )  # Return empty string for State component

        # TODO: Enable IHC subtype change handler in future work
        # @ihc_subtype_dropdown.change(
        #     inputs=[settings_input, ihc_subtype_dropdown],
        #     outputs=[settings_input],
        # )
        # def update_ihc_subtype(settings_df, ihc_subtype):
        #     """Update IHC Subtype column when dropdown changes."""
        #     if settings_df is None or len(settings_df) == 0:
        #         return settings_df
        #     updated_df = update_settings_column(settings_df, "IHC Subtype", ihc_subtype)
        #     return gr.Dataframe(value=updated_df)

        @seg_config_dropdown.change(
            inputs=[settings_input, seg_config_dropdown],
            outputs=[settings_input],
        )
        def update_seg_config(settings_df, seg_config):
            """Update Segmentation Config column when dropdown changes."""
            if settings_df is None or len(settings_df) == 0:
                return settings_df
            updated_df = update_settings_column(
                settings_df, "Segmentation Config", seg_config
            )
            return gr.Dataframe(value=updated_df)

        @settings_csv.upload(
            inputs=[settings_csv],
            outputs=[settings_input],
        )
        def read_settings(file):
            if file is None:
                return None
            df = load_settings(file.name if hasattr(file, "name") else file)
            # Validate here so the user sees what was changed: warnings from
            # the table's own .change handler don't reach the page when the
            # change comes from this upload.
            validated = validate_settings(
                df,
                _pipeline.cancer_subtype_name_map,
                _pipeline.cancer_subtypes,
                _pipeline.reversed_cancer_subtype_name_map,
            )
            if isinstance(validated, pd.DataFrame):
                df = validated
            return gr.Dataframe(df, visible=True)

        def analyze_with_tcga_support(
            input_mode_val,
            slides,
            tcga_slide_path,
            settings_input_val,
            site_type,
            sex,
            tissue_site,
            cancer_subtype,
            ihc_subtype,
            seg_config,
            user_dir,
            slide_ids,
            session_id,
            paladin_weights=DEFAULT_PALADIN_WEIGHTS,
            tcga_id="",  # last, so existing positional API callers still work
            progress=gr.Progress(track_tqdm=True),
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Wrapper to handle both file upload and TCGA slide inputs."""
            # Determine the slides to analyze based on input mode
            if input_mode_val == "Fetch from TCGA":
                if not tcga_slide_path:
                    raise gr.Error(
                        "Please fetch a TCGA slide first using the 'Fetch Slide' button."
                    )
                if not fetched_slide_matches(tcga_id, tcga_slide_path):
                    # Settings are pre-filled from the fetched slide's TCGA
                    # metadata, so analyzing now would use another slide's.
                    raise gr.Error(
                        f"The TCGA Slide ID ({tcga_id.strip()}) is not the slide "
                        f"that was fetched ({Path(tcga_slide_path).name}). Click "
                        "'Fetch Slide' to load it and its settings first."
                    )
                # Create a mock file-like object for the TCGA slide
                slides = [Path(tcga_slide_path)]

                # Regenerate settings for the single TCGA slide to avoid issues
                # with stale settings from previously uploaded slides
                slide_name = Path(tcga_slide_path).name
                settings_input_val = pd.DataFrame(
                    [
                        [
                            slide_name,
                            site_type,
                            sex,
                            tissue_site,
                            cancer_subtype,
                            seg_config,
                            # Barcode only (file names add a 36-char UUID)
                            Path(tcga_slide_path).name.split(".")[0],
                        ]
                    ],
                    columns=SETTINGS_COLUMNS,
                )
            elif slides is None or len(slides) == 0:
                raise gr.Error("Please upload at least one slide.")

            # Call the original analyze_slides function
            yield from analyze_slides(
                slides,
                settings_input_val,
                site_type,
                sex,
                tissue_site,
                cancer_subtype,
                ihc_subtype,
                seg_config,
                user_dir,
                slide_ids=slide_ids,
                session_id=session_id,
                paladin_weights=paladin_weights,
                progress=progress,
                request=request,
                profile=profile,
            )

        # While a run is in progress, the slide and its settings can't change:
        # otherwise the run's results would land next to a different slide.
        run_locked_inputs = [
            input_mode,
            input_slides,
            existing_slides_dropdown,
            refresh_existing_btn,
            tcga_id_input,
            fetch_button,
            *slide_setting_outputs,
            paladin_weights_radio,
            # the run has read its settings; edits now would sit next to
            # results computed with the old ones
            settings_input,
            settings_csv,
        ]

        def lock_inputs(locked: bool):
            return (
                *[gr.update(interactive=not locked) for _ in run_locked_inputs],
                gr.update(visible=not locked),  # example slide IDs
            )

        lock_outputs = [*run_locked_inputs, tcga_examples.dataset]

        analyze_button.click(
            lambda: (gr.update(visible=True), *lock_inputs(True)),
            outputs=[cancel_button, *lock_outputs],
            queue=False,
        )
        analyze_event = analyze_button.click(
            analyze_with_tcga_support,
            inputs=[
                input_mode,
                input_slides,
                tcga_slide_path_state,
                settings_input,
                site_dropdown,
                sex_dropdown,
                tissue_site_dropdown,
                cancer_subtype_dropdown,
                ihc_subtype_dropdown,
                seg_config_dropdown,
                user_dir_state,
                slide_ids_state,
                session_id_input,
                paladin_weights_radio,
                tcga_id_input,
            ],
            outputs=[
                settings_input,
                slide_masks,
                aeon_output_table,
                aeon_note,
                aeon_download_button,
                paladin_output_table,
                paladin_note,
                paladin_download_button,
                user_dir_state,
                analyze_button,
                clear_button,
            ],
            queue=True,
            # More than the GPU slots: cached results return without waiting,
            # and runs needing the GPU wait in gpu_queue, which reports their
            # position (Gradio's own queue gives no estimate).
            concurrency_limit=gpu_queue.slots + gpu_queue.max_waiting,
            concurrency_id="analyze",
            show_progress_on=paladin_output_table,
        )
        analyze_event.then(
            lambda: (gr.update(visible=False), *lock_inputs(False)),
            outputs=[cancel_button, *lock_outputs],
            queue=False,
        )

        def cancel_analysis(request: gr.Request):
            """Stop this session's run; the worker thread sees the flag."""
            if run_control.cancel_session(request.session_hash if request else None):
                gr.Info("Analysis cancelled.")
            return (
                gr.update(visible=False),
                gr.update(interactive=True),
                gr.update(interactive=True),
                *cleared_results(),  # no stale results or progress left behind
                *lock_inputs(False),
            )

        cancel_button.click(
            cancel_analysis,
            outputs=[
                cancel_button,
                analyze_button,
                clear_button,
                *result_outputs,
                *lock_outputs,
            ],
            cancels=[analyze_event],
            queue=False,
        )
        settings_input.change(
            lambda df: validate_settings(
                df,
                _pipeline.cancer_subtype_name_map,
                _pipeline.cancer_subtypes,
                _pipeline.reversed_cancer_subtype_name_map,
            ),
            inputs=[settings_input],
            outputs=[settings_input],
        )

        @clear_button.click(
            outputs=[
                input_slides,
                slide_masks,
                paladin_output_table,
                paladin_note,
                paladin_download_button,
                aeon_output_table,
                aeon_note,
                aeon_download_button,
                settings_input,
                settings_csv,
                tcga_id_input,
                tcga_status,
                tcga_slide_path_state,
                input_mode,
                tcga_input_group,
                settings_owner_state,
                *slide_setting_outputs,
            ],
        )
        def clear_fn():
            return (
                None,  # input_slides
                None,  # slide_masks
                empty_paladin_table(),  # paladin_output_table
                gr.Markdown(visible=False),  # paladin_note
                gr.DownloadButton(visible=False),  # paladin_download_button
                gr.Dataframe(visible=False),  # aeon_output_table
                gr.Markdown(visible=False),  # aeon_note
                gr.DownloadButton(visible=False),  # aeon_download_button
                gr.Dataframe(visible=False),  # settings_input
                gr.File(visible=False),  # settings_csv
                "",  # tcga_id_input
                gr.Textbox(visible=False),  # tcga_status
                None,  # tcga_slide_path_state
                "Upload Files",  # input_mode - reset to default
                gr.Group(visible=False),  # tcga_input_group - hide TCGA inputs
                None,  # settings_owner_state
                *default_slide_settings(),
            )

        demo.load(
            create_user_directory,
            inputs=[user_dir_state],
            outputs=[user_dir_state],
        )

        # Add My Files and My Results tabs for user storage
        # On HF Spaces: visible for logged-in users
        # Locally: always visible with "local_user" for debugging
        gr.Markdown("---")
        if IS_HF_SPACES:
            user_storage_header = gr.Markdown(
                "## User Storage (Logged-In Users Only)", visible=False
            )
            user_storage_info = gr.Markdown(
                "The tabs below are only accessible to logged-in users. "
                "Upload and view your slides and analysis results.",
                visible=False,
            )
        else:
            gr.Markdown("## User Storage (Local Debug Mode)")
            gr.Markdown(
                "🔧 **Debug Mode**: Files stored as user 'local_user' in `/tmp/mosaic_user_data/local_user/`"
            )

        # User storage tabs - initially hidden on HF Spaces, visible locally
        with gr.Tabs(visible=not IS_HF_SPACES) as user_storage_tabs:
            with gr.Tab("My Files") as my_files_tab:
                from mosaic.ui.user_tabs import create_my_files_tab

                my_files_components = create_my_files_tab(session_id_input)

            with gr.Tab("My Results") as my_results_tab:
                from mosaic.ui.user_tabs import create_my_results_tab

                my_results_components = create_my_results_tab(session_id_input)

        # Load a tab's contents whenever it is opened: they showed "Loading..."
        # (locally) or went stale after an upload or analysis until Refresh.
        files_load_kwargs = {
            "fn": my_files_components["load_files"],
            "inputs": [session_id_input],
            "outputs": [
                my_files_components["storage_usage"],
                my_files_components["files_table"],
                my_files_components["file_action_status"],
                my_files_components["slide_download_file"],
            ],
        }
        results_load_kwargs = {
            "fn": my_results_components["load_results"],
            "inputs": [session_id_input],
            "outputs": [
                my_results_components["results_table"],
                my_results_components["result_action_status"],
                my_results_components["result_download_file"],
            ],
        }
        my_files_tab.select(**files_load_kwargs)
        my_results_tab.select(**results_load_kwargs)
        if not IS_HF_SPACES:
            # On HF Spaces on_page_load (below) fills both tabs after sign-in.
            demo.load(**files_load_kwargs)
            demo.load(**results_load_kwargs)

        # On HF Spaces: demo.load(js=...) reads the session ID from
        # localStorage AND sets a "JS ran" flag.  Gradio re-fires
        # demo.load() on WebSocket reconnections WITHOUT re-executing
        # the JS — so the flag stays at its default "".  The Python
        # handler detects this and returns gr.skip() to preserve the
        # UI state instead of overwriting the logged-in display.
        if IS_HF_SPACES:
            _load_files = my_files_components["load_files"]
            _load_results = my_results_components["load_results"]

            _LS_JS = "() => [localStorage.getItem('mosaic_session_id') || '', '1']"

            def on_page_load(session_id_from_browser, js_ran):
                """Handle page load: check login, load files, load results.

                On WebSocket reconnections, Gradio re-fires demo.load()
                but does NOT re-execute the js= parameter.  The js_ran
                flag stays at its default "" on reconnections, allowing
                us to return gr.skip() and preserve the current UI state.
                """
                from mosaic.ui.oauth import get_user_by_session_id, _sessions

                # Reconnection detection: JS didn't run → skip all updates
                if js_ran != "1":
                    logger.debug("on_page_load: reconnection detected, skipping")
                    return gr.skip()

                sid_repr = (
                    session_id_from_browser[:8] + "..."
                    if session_id_from_browser
                    else "(empty)"
                )
                logger.info(
                    f"on_page_load: sid={sid_repr}, "
                    f"active_sessions={len(_sessions)}"
                )

                if not session_id_from_browser:
                    return _build_logged_out_result()

                userinfo = get_user_by_session_id(session_id_from_browser)

                if userinfo is not None:
                    username = userinfo.get("preferred_username", "User")
                    login_out = (
                        gr.update(
                            value=f"Signed in as **{username}**",
                            visible=True,
                        ),
                        gr.update(visible=True),  # logout_button
                        gr.update(visible=True),  # user_storage_tabs
                        gr.update(visible=True),  # user_storage_header
                        gr.update(visible=True),  # user_storage_info
                    )
                else:
                    return _build_logged_out_result()

                # Load storage usage + existing slides for the analysis page
                storage_out = load_storage_usage(session_id=session_id_from_browser)
                existing_out = load_existing_slides(session_id=session_id_from_browser)

                # Load user files and results tabs
                try:
                    files_out = _load_files(session_id=session_id_from_browser)
                except Exception as e:
                    logger.error(f"on_page_load: _load_files error: {e}")
                    files_out = (
                        f"**Storage:** Error: {e}",
                        [],
                        gr.Textbox(visible=False),
                        gr.File(visible=False),
                    )
                try:
                    results_out = _load_results(session_id=session_id_from_browser)
                except Exception as e:
                    logger.error(f"on_page_load: _load_results error: {e}")
                    results_out = (
                        [],
                        gr.Textbox(visible=False),
                        gr.File(visible=False),
                    )

                # login(5) + session_id(1) + storage(2) + existing(1)
                # + files(4) + results(3) = 16
                return (
                    *login_out,
                    session_id_from_browser,
                    *storage_out,
                    existing_out,
                    *files_out,
                    *results_out,
                )

            def _build_logged_out_result():
                """Build the full logged-out output tuple (16 elements)."""
                return (
                    gr.update(
                        value="[Sign in with HuggingFace](/api/auth/login) to save slides and results",
                        visible=True,
                    ),
                    gr.update(visible=False),  # logout_button
                    gr.update(visible=False),  # user_storage_tabs
                    gr.update(visible=False),  # user_storage_header
                    gr.update(visible=False),  # user_storage_info
                    "",  # session_id_input
                    gr.Markdown(visible=False),  # storage_usage_warning
                    gr.Row(visible=False),  # existing_file_row
                    gr.Dropdown(choices=[], value=None),  # existing_slides_dropdown
                    "**Storage:** Not logged in",
                    [],  # files_table
                    gr.Textbox(visible=False),
                    gr.File(visible=False),
                    [],  # results_table
                    gr.Textbox(visible=False),
                    gr.File(visible=False),
                )

            demo.load(
                on_page_load,
                inputs=[session_id_input, _js_ran_flag],
                outputs=[
                    # login state (5)
                    login_status_md,
                    logout_button,
                    user_storage_tabs,
                    user_storage_header,
                    user_storage_info,
                    # persist session_id for subsequent button clicks (1)
                    session_id_input,
                    # analysis page: storage + existing slides (3)
                    storage_usage_warning,
                    existing_file_row,
                    existing_slides_dropdown,
                    # files tab (4)
                    my_files_components["storage_usage"],
                    my_files_components["files_table"],
                    my_files_components["file_action_status"],
                    my_files_components["slide_download_file"],
                    # results tab (3)
                    my_results_components["results_table"],
                    my_results_components["result_action_status"],
                    my_results_components["result_download_file"],
                ],
                js=_LS_JS,
            )

            # Sign-out: clear localStorage and reload.
            # On reload, demo.load fires; JS reads empty localStorage
            # and returns ['', '1']; on_page_load sees empty session_id
            # and returns the logged-out state.
            logout_button.click(
                fn=None,
                inputs=None,
                js="() => { localStorage.removeItem('mosaic_session_id'); location.reload(); }",
            )

    # Use hardware-specific concurrency limit
    # T4 GPUs (16GB) can only handle one analysis at a time to prevent OOM
    # Higher-memory GPUs and ZeroGPU can handle multiple concurrent analyses
    demo.queue(max_size=10, default_concurrency_limit=DEFAULT_CONCURRENCY_LIMIT)

    # OAuth routes for HF Spaces (sdk:docker):
    # Custom OAuth routes (/api/auth/login, /api/auth/callback, /api/auth/logout)
    # are mounted via the lifespan protocol in create_oauth_lifespan(). This
    # ensures routes survive launch() recreating the app. Identity is read from
    # our server-side session (mosaic_auth cookie), not gr.OAuthProfile, which
    # returns the Space owner's identity on Docker SDK Spaces.

    # Register cleanup handler for graceful shutdown
    import atexit

    def cleanup_on_exit():
        """Signal background thread to stop and log telemetry shutdown."""
        _pipeline.request_shutdown()
        logger.info("Shutdown signal sent to background model download thread")

        # Log app shutdown for telemetry
        tracker.log_app_shutdown()

        # Upload telemetry to HF Dataset if configured
        if os.environ.get("MOSAIC_TELEMETRY_HF_REPO"):
            tracker.upload_to_hf()

    atexit.register(cleanup_on_exit)

    # Start heartbeat thread for telemetry (every 5 minutes)
    # Also uploads telemetry on each heartbeat to ensure data is saved before HF Spaces sleep
    def heartbeat_worker():
        from mosaic.maintenance import reap_ephemeral

        while not _pipeline.is_shutdown_requested():
            time.sleep(tracker.config.heartbeat_interval_sec)
            tracker.log_heartbeat()
            try:
                reap_ephemeral()  # stale per-session result folders
            except Exception as e:  # pylint: disable=broad-except
                logger.warning(f"Session cleanup failed: {e}")
            # Restart (when supervised) if an analysis is stuck on the GPU.
            health.check_wedged(gpu_queue.status())
            # Upload telemetry on each heartbeat to avoid data loss when HF Spaces goes to sleep
            # (atexit handlers may not run when the container is frozen/killed)
            tracker.upload_to_hf()

    heartbeat_thread = threading.Thread(target=heartbeat_worker, daemon=True)
    heartbeat_thread.start()

    # On HF Spaces, mount custom OAuth routes via the lifespan protocol.
    # Gradio's launch() recreates the app, but the lifespan handler receives
    # the final App instance, so routes added there survive.
    launch_kwargs = {"app_kwargs": {"lifespan": _app_lifespan}}

    demo.launch(
        server_name=server_name,
        share=share,
        server_port=server_port,
        show_error=True,
        favicon_path=current_dir / "favicon.svg",
        # Reject oversized uploads before they land on disk.
        max_file_size=os.environ.get("MOSAIC_MAX_UPLOAD_SIZE", "5gb"),
        **launch_kwargs,
    )
