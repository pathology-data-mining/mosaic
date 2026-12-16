---
title: Mosaic
emoji: 🧬
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
license: other
license_name: msk-mosaic-terms-of-use
license_link: https://huggingface.co/spaces/raylim/mosaic/blob/main/TERMS.md
hf_oauth: true
---

# Mosaic: H&E Whole Slide Image Cancer Subtype and Biomarker Inference

Mosaic is a deep learning model designed for predicting cancer subtypes and biomarkers from Hematoxylin and Eosin (H&E) stained whole slide images (WSIs). This repository provides the code, pre-trained models, and instructions to use Mosaic for your own datasets.

> **License and terms of use.** Mosaic is **not** open-source software. Its code, models and outputs are provided by Memorial Sloan Kettering Cancer Center under the [Terms of Use](TERMS.md): academic research and non-commercial use only; not for diagnosis, treatment or patient care; no redistribution or commercial use without MSK's written permission. Do not submit personally identifiable or protected health information. Read the [Terms of Use](TERMS.md) before using Mosaic.

## Table of Contents

- [System Requirements](#system-requirements)
- [Pre-requisites](#pre-requisites)
- [Installation](#installation)
- [Deploying to Hugging Face Spaces](#deploying-to-hugging-face-spaces)
- [Usage](#usage)
  - [Initial Setup](#initial-setup)
  - [Web Application](#web-application)
  - [Command Line Interface](#command-line-interface)
  - [Notes](#notes)
- [Output Files](#output-files)
- [Examples](#examples)
- [Advanced Usage](#advanced-usage)
- [User Storage Management (HF Spaces)](#user-storage-management-hf-spaces)
  - [My Files Tab](#my-files-tab)
  - [My Results Tab](#my-results-tab)
  - [Storage Quotas](#storage-quotas)
  - [Local Debug Mode](#local-debug-mode)
- [CSV File Format](#csv-file-format)
- [Cancer Subtypes](#cancer-subtypes)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Architecture](#architecture)
- [License](#license)

### System requirements

Supported systems:

- Linux (x86) with GPU (NVIDIA CUDA)

### Pre-requisites

- [python3.11](https://www.python.org/)
- [uv](https://docs.astral.sh/uv/)

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

## Installation

```bash
git clone https://github.com/pathology-data-mining/mosaic.git
cd mosaic
uv sync
```

Note that when installing via `uv sync`, the virtual environment will be created in the `./.venv` directory. To activate it, run:

```bash
source .venv/bin/activate
```

`uv sync` installs the exact versions recorded in `uv.lock`, including the public git dependencies Paladin (`https://github.com/kmboehm/paladin.git`, pinned commit) and Mussel (`mussel-pathology`, tag `v1.6.0`). No GitHub SSH key or token is needed.

Alternatively, to create the virtual environment in another directory (e.g. `mosaic-venv`), point uv at it:

```bash
UV_PROJECT_ENVIRONMENT=mosaic-venv uv sync --python 3.11
source mosaic-venv/bin/activate
```

Installing the repository with `uv pip install` is not supported: the dependency overrides in `pyproject.toml` (`[tool.uv] override-dependencies`) apply only to `uv sync`/`uv lock`.

### Tesla P40 Environment

Recent prebuilt PyTorch CUDA wheels no longer include `sm_61`, so Tesla P40 GPUs
require a separate environment with source-built `torch` and `torchvision`.

```bash
make install-p40
source mosaic-p40/bin/activate
pytest tests/test_hardware.py -v
```

Prerequisites:
- `python3.11`
- CUDA development toolkit at `/usr/local/cuda-12.4` or `CUDA_HOME` set explicitly
- `git` and `cmake`

The bootstrap script lives at `scripts/setup_mosaic_p40_env.sh` and builds
`torch==2.5.1` plus `torchvision==0.20.1` from source with
`TORCH_CUDA_ARCH_LIST=6.1`.

## Deploying to Hugging Face Spaces

The public Mosaic Space runs as a **Docker SDK** Space (`sdk: docker` in the front matter above): Hugging Face builds the image from the `Dockerfile`, whose command `mosaic` runs the web UI under a supervisor (`MOSAIC_SUPERVISE=1`).

### Prerequisites

1. You need to be added to the [PDM Group](https://huggingface.co/PDM-Group) on Hugging Face to access the models
2. Create a Hugging Face access token with read permissions for the PDM-Group space

### Deployment Steps

1. Create a new Space on Hugging Face with the Docker SDK and GPU hardware (the app has T4-specific settings)
2. In your Space settings, add a secret named `HF_TOKEN` with your Hugging Face access token
3. Add the Space as a git remote and deploy the current commit:

    ```bash
    git remote add hf git@hf.co:spaces/<user>/<space>
    scripts/deploy_hf_space.sh hf
    ```

    The GitHub history contains a large file the Space repository rejects, so the script pushes a commit with the same file tree on top of the Space's own history. Its `Source-Commit:` trailer records the GitHub commit, which the app reports as `mosaic_commit`.
4. After the rebuild, `https://<space-host>/healthz` reports health, the GPU queue, memory use and `mosaic_commit`; check that it matches the commit you deployed

The maintainers deploy to a staging Space first and then to production. `scripts/hf_space_e2e.py` (`make e2e-hf-space`) checks a deployed Space end to end with a real browser and a full analysis of a public TCGA slide; see [scripts/README.md](scripts/README.md).

### Zero GPU Configuration

`app.py` and `requirements.txt` are an alternative entry point for a Gradio-SDK Space on ZeroGPU hardware; the Docker Space does not use them. There, the `@spaces.GPU` decorator allocates the GPU only for feature extraction (CTransPath and Optimus) and Aeon/Paladin inference (60 s per call for free users, 300 s for PRO users); tissue segmentation runs without the GPU. Outside ZeroGPU the decorator does nothing.

## Usage

### Initial Setup

<b>NOTE</b>: In order to run this app, the user needs to be added to the [PDM Group](https://huggingface.co/PDM-Group) and the user needs to set the following environment variable. The token may be obtained from clicking on the user icon on the top right of the HuggingFace website and selecting "Access Tokens". When creating the token, select all read options for your private space and the PDM-Group space.

```bash
export HF_TOKEN="TOKEN-FROM-HUGGINGFACE"
```

Additionally, set the location for huggingface home where models and other data from HuggingFace may be downloaded.

```bash
export HF_HOME="PATH-TO-HUGGINGFACE-HOME"
```

### Web Application

Run the web application with:

```bash
mosaic
```

It will start a web server on port 7860 by default. You can access the web interface by navigating to `http://localhost:7860` in your web browser.

### Command Line Interface

To process a single WSI, use the following command:

```bash
mosaic --slide-path /path/to/your/wsi.svs --output-dir /path/to/output/directory
```

To process a batch of WSIs, use:

```bash
mosaic --slide-csv /path/to/your/wsi_list.csv --output-dir /path/to/output/directory
```

Use the native `mosaic` command unless you specifically need Docker. For Docker-based
execution, use `./mosaic-docker` and see [README-docker.md](README-docker.md).

#### Complete CLI Options Reference

##### Processing Options

- `--slide-path PATH`: Path to a single slide (`.svs`, `.tif` or `.tiff`). Cannot be combined with `--slide-csv` or given twice (list several slides in a `--slide-csv`)
- `--slide-csv PATH`: CSV file with slide settings for batch processing (see [CSV File Format](#csv-file-format))
- `--output-dir PATH`: Directory to save output results (required for CLI processing; created if needed). Existing result files with the same names are overwritten, with a warning listing them

Inputs are checked before any model is downloaded or loaded: missing or unreadable
slides, unsupported file types, unrecognised settings values, a missing `--sex` where
Aeon must run, and an unusable `--output-dir` are all reported at once as
`mosaic: error: ...` with exit code 2.

##### Single Slide Parameters

These options apply when using `--slide-path` for single slide processing.
Options with a fixed set of values (`--site-type`, `--sex`, `--segmentation-config`, `--paladin-weights`, `--ihc-subtype`) accept them in any case, e.g. `--sex female`.

- `--site-type {Primary,Metastatic}`: Site type of the slide (default: `Primary`)
- `--cancer-subtype SUBTYPE`: OncoTree code (e.g. `LUAD`) or subtype name, in any case (default: `Unknown`, which lets Aeon infer it). An unrecognised value is an error rather than being treated as `Unknown`
- `--segmentation-config {Biopsy,Resection,TCGA}`: Tissue segmentation configuration (default: `Biopsy`)
- `--ihc-subtype SUBTYPE`: Breast IHC subtype (`HR+/HER2+`, `HR+/HER2-`, `HR-/HER2+`, `HR-/HER2-`). Accepted for compatibility but **currently has no effect** on the analysis
- `--sex {Male,Female}`: Patient sex; required when the cancer subtype is `Unknown`, because Aeon uses it
- `--tissue-site SITE`: Tissue site, in any case (default: `Unknown`); an unrecognised site is an error
  - Examples: `Lung`, `Breast`, `Colon`, `Liver`, `Brain`, `Lymph Node`, `Bone`
  - See `data/tissue_site_original_to_idx.csv` for complete list
- `--paladin-weights {ats,subtype}`: Which Paladin biomarker models to use (default: `ats`). Applies to single-slide and batch (`--slide-csv`) runs. See [Paladin Biomarker Weights](#paladin-biomarker-weights)

##### Performance & Processing

- `--num-workers N`: DataLoader workers for tile feature extraction (default: chosen for the GPU)
  - On most GPUs at least 8 workers are used (`max(N, 8)`), so only values above 8 change anything
  - On a T4 or ZeroGPU the hardware defaults (4 and 0 workers) are used regardless
  - Aeon and Paladin inference always use 0 workers (the features are already in memory)

##### Model Management

- `--skip-model-download`: Skip downloading models from HuggingFace (assumes models are already cached)
- `--download-models-only`: Download models from HuggingFace and exit without running analysis

##### Web Server Options

- `--server-name ADDRESS`: Server address for Gradio web interface (default: `0.0.0.0`)
- `--server-port PORT`: Server port for Gradio web interface (default: uses `GRADIO_SERVER_PORT` env var or 7860)
- `--share`: Create a public shareable link for the Gradio interface (use with caution)

##### Debugging

- `--debug`: Enable debug logging (creates `debug.log` file with detailed information)

##### Getting Help

See all available options with:

```bash
mosaic --help
```

If setting port to run in server mode, you may check for available ports using `ss -tuln | grep :PORT` where PORT is the port number you want to check. No output indicates the port may be available. If port is available, set environment variable `export GRADIO_SERVER_PORT="PORT"`

### Notes

- The first time you run the application, it will download the necessary models from HuggingFace. This may take some time depending on your internet connection.
- The models are downloaded to the Hugging Face cache (`$HF_HOME/hub`, default `~/.cache/huggingface/hub`) at the revisions pinned in `src/mosaic/model_versions.py`.

## Output Files

### Single Slide Processing

When processing a single slide, the following files are generated in the output directory:

- `{slide_name}_mask.png`: Visualization of the tissue segmentation
- `{slide_name}_aeon_results.csv`: Cancer subtype predictions (`Cancer Subtype`, `Confidence`). Written only when Aeon ran, i.e. the cancer subtype was `Unknown`
- `{slide_name}_paladin_results.csv`: Biomarker predictions, with columns `Slide`, `Cancer Subtype`, `Biomarker`, `Prob. Present`, `Weights` (the same as the web UI's download). `Weights` shows which Paladin models produced each prediction. A blank `Prob. Present` means that biomarker's model failed to run (a warning is logged).
- `run_metadata.json`: Provenance for every output in the directory: Mosaic version and commit, Mussel and Paladin versions and commits, pinned model revisions, tile-subsampling settings, and the run's inputs

Cancer subtypes are written as `Name (CODE)`, e.g. `Lung Adenocarcinoma (LUAD)`.

### Batch Processing

A batch writes, for each sample (a slide, or the slides sharing a Sample ID), as soon as that sample finishes:

- `{NNN}_{slide_name}_mask.png`: Tissue segmentation of each slide (`NNN` is the slide's row number in the CSV, from `000`)
- `{sample_id}_aeon_results.csv`: Cancer subtype predictions, when Aeon ran for the sample
- `{sample_id}_paladin_results.csv`: Biomarker predictions; the `Slide` column holds the Sample ID

Characters that cannot appear in file names (such as `/` or spaces) are replaced with `_` in
`{sample_id}`; Sample IDs that would then share a file name (e.g. `pt 1` and `pt_1`) are refused.
When all samples are done it writes:

- `combined_aeon_results.csv`: `Cancer Subtype` plus one confidence column per sample, named by its Sample ID (samples whose subtype was given have no column)
- `combined_paladin_results.csv`: Biomarker predictions for all samples
- `run_metadata.json` (written once the inputs have passed the checks)

If a sample fails (for example, out of GPU memory), a one-line error is logged and the
full traceback is appended to `failed_samples.log`; the remaining samples still run, the
combined files cover the samples that succeeded, and `mosaic` ends with a summary and exit
code 1.

Rerunning a batch into the same `--output-dir` first removes that batch's earlier result
files (the per-sample, combined and mask files for its Sample IDs, and `failed_samples.log`),
listing them in a warning, so no old result is left looking like part of the new run.

**Changed in this version** (for scripts reading the outputs): Paladin CSVs name the sample
column `Slide` (it was `Sample` in batch files) and write subtypes as `Name (CODE)` (they
were OncoTree codes in per-sample files); `{sample_id}` in file names is made file-safe;
no Aeon file is written for a sample whose subtype was given (it held a placeholder `1.0`).

## Examples

### Example 1: Process a single slide with unknown cancer type

```bash
mosaic --slide-path /data/slides/sample.svs \
       --output-dir /data/results \
       --site-type Primary \
       --cancer-subtype Unknown \
       --segmentation-config Resection \
       --sex Female \
       --tissue-site Lung
```

### Example 2: Process a single slide with a known cancer subtype

Aeon is skipped and `--sex` is optional; the subtype can be a code or a name, in any case.

```bash
mosaic --slide-path /data/slides/breast_sample.svs \
       --output-dir /data/results \
       --cancer-subtype BRCA \
       --segmentation-config Biopsy \
       --tissue-site Breast
```

### Example 3: Process multiple slides from CSV

Create a CSV file `slides.csv` with the following format:

```csv
Slide,Site Type,Cancer Subtype,Segmentation Config,Sex,Tissue Site,Sample ID
/data/slides/sample1.svs,Primary,Unknown,Resection,Female,Lung,
/data/slides/sample2.svs,Metastatic,LUAD,Biopsy,,Liver,
/data/slides/patient7_block1.svs,Primary,BRCA,TCGA,Female,Breast,patient7
/data/slides/patient7_block2.svs,Primary,BRCA,TCGA,Female,Breast,patient7
```

The two `patient7` slides share a Sample ID, so they are analysed together as one sample.

Then run:

```bash
mosaic --slide-csv slides.csv --output-dir /data/results
```

## Advanced Usage

### Model Management

#### Download Models Before Processing

To download models from HuggingFace without running any analysis:

```bash
mosaic --download-models-only
```

Or using the Makefile:

```bash
make download-models
```

#### Skip Model Download

If models are already cached and you want to skip the download check:

```bash
mosaic --skip-model-download --slide-path /path/to/slide.svs --output-dir /path/to/output
```

This is useful for offline processing or when you know models are already cached.

### Adjusting Performance

On GPUs other than a T4 or ZeroGPU you can raise the number of tile-extraction workers above the minimum of 8 if you have spare CPU cores:

```bash
mosaic --slide-path /path/to/slide.svs \
       --output-dir /path/to/output \
       --num-workers 16
```

### Running in Server Mode

To run Mosaic as a web server accessible from other machines:

```bash
export GRADIO_SERVER_PORT=7860
mosaic --server-name 0.0.0.0 --server-port 7860
```

Check for available ports using:

```bash
ss -tuln | grep :7860
```

To share the application publicly (use with caution):

```bash
mosaic --share
```

### Debug Mode

Enable debug logging for troubleshooting:

```bash
mosaic --debug
```

This will create a `debug.log` file with detailed information about the processing steps.

## User Storage Management (HF Spaces)

When running Mosaic on HuggingFace Spaces, logged-in users have access to ephemeral file storage for uploaded slides and analysis results. This feature allows you to:

- **Re-analyze slides** with different settings without re-uploading
- **View previous analysis results** from past sessions
- **Download results** at any time during your session

**Important**: All stored files are **ephemeral** and will be deleted when the HuggingFace Spaces instance restarts. This typically happens during updates or when the instance is idle for extended periods.

### My Files Tab

The **My Files** tab (visible only when logged in) provides access to your uploaded slides:

**Features:**
- **Storage usage display**: Shows current usage vs. quota (e.g., "2.3 GB / 5 GB")
- **Color-coded warnings**:
  - 💾 Normal: < 80% quota used
  - ⚠️ Warning: 80-99% quota used (delete old files to free space)
  - ⛔ Error: ≥ 100% quota exceeded (upload blocked until space freed)
- **File browser**: View all uploaded slides with:
  - Slide ID (unique identifier)
  - Original filename
  - File size
  - Upload date
  - Number of analyses performed
- **File actions**:
  - **Download**: Download original slide file
  - **Delete**: Remove slide and all associated analysis results
  - **Refresh**: Update file list

**Typical workflow:**
1. Upload slides via main analysis tab
2. Review uploaded files in My Files tab
3. Delete old slides when approaching quota limit

### My Results Tab

The **My Results** tab (visible only when logged in) displays all analysis results from your session:

**Features:**
- **Results browser**: View all analyses with:
  - Analysis ID (unique identifier)
  - Slide name
  - Analysis date/time
  - Predicted cancer subtype
  - Analysis settings (sex, tissue site, site type)
- **Result viewer**: Select an analysis to view:
  - Full metadata (settings, timestamps)
  - Tissue segmentation mask (PNG)
  - Aeon predictions (top cancer subtypes with confidence scores)
  - Paladin biomarker predictions (if applicable)
- **Result actions**:
  - **View**: Display full analysis details
  - **Download ZIP**: Download all results as a ZIP file
  - **Delete**: Remove specific analysis result
  - **Refresh**: Update results list

**Download ZIP contents:**
```
{analysis_id}.zip
├── metadata.json          # Analysis settings and timestamps
├── slide_mask.png         # Tissue segmentation visualization
├── {analysis_id}_aeon_results.csv      # Cancer subtype predictions
└── {analysis_id}_paladin_results.csv   # Biomarker predictions (if available)
```

### Storage Quotas

**Per-user quota**: 5 GB (default)

This limit (`MOSAIC_USER_STORAGE_QUOTA_GB`) prevents disk exhaustion on shared HuggingFace Spaces instances. When you reach your quota:

1. **Upload blocking**: New slides are not saved to your storage until space is freed
2. **Manual cleanup**: Delete files via the My Files tab

**Server-side limits** (all users, including anonymous ones):
- Uploads larger than `MOSAIC_MAX_UPLOAD_SIZE` (default `5gb`) are rejected before they reach disk.
- Uploaded files must be readable whole-slide images; renamed or truncated files are rejected with an error.
- Per-session result files and temporary folders are deleted after `MOSAIC_SESSION_TTL_HOURS` hours (default 12; 1 hour when the disk is 90% full). Your stored slides and saved results are not affected.

**Sharing the GPU** (defaults apply on HF Spaces; `0` disables a limit):
- Analyses that need the GPU run one at a time (T4); cached TCGA results are returned immediately without waiting. While waiting you see how many analyses are ahead and an estimated wait. At most `MOSAIC_MAX_GPU_WAITING` (10) analyses can wait.
- **Cancel** stops a running analysis and frees the GPU; closing the browser tab does the same.
- One GPU analysis at a time per signed-in user (anonymous: per browser tab).
- At most `MOSAIC_MAX_SLIDES_PER_RUN` (10) slides per run.
- `MOSAIC_MAX_RUN_MINUTES` (90): GPU time per run. Samples not started by then are skipped; finished samples are returned with a note.
- `MOSAIC_MAX_SAMPLE_MINUTES` (45): an analysis of one sample is stopped after this long.
- Use the command line or Docker image for larger batches or slides; these limits apply only to the web UI.

**Self-healing:** `GET /healthz` reports `ok` (HTTP 200) or `unhealthy` (503) with the GPU queue state. The app marks itself unhealthy after a fatal CUDA error, or when an analysis makes no progress for `MOSAIC_WEDGED_MINUTES` (60). In the Docker image (`MOSAIC_SUPERVISE=1`) the UI then restarts automatically.

**Typical storage usage:**
- Small WSI (biopsy): 100-300 MB
- Medium WSI (tissue section): 500 MB - 1 GB
- Large WSI (whole tissue): 1-2 GB
- Analysis results: ~1-2 MB each (negligible)

**Example**: With a 5 GB quota, you can store approximately **5-10 slides** concurrently.

### Local Debug Mode

When running Mosaic **locally** (not on HuggingFace Spaces), the My Files and My Results tabs are still available for debugging:

- All files are stored under a **universal "local_user"** username
- Storage path: `/tmp/mosaic_user_data/local_user/`
- UI shows **🔧 [Local Debug Mode]** indicator
- Files are still ephemeral (cleared on system reboot)
- No authentication required

This mode is useful for:
- Testing the storage feature locally
- Debugging upload/result workflows
- Development and testing

**Enable local debug mode:**
```bash
# Simply run locally (not on HuggingFace Spaces)
make run-ui
# or
mosaic
```

The tabs will automatically detect local mode and show the debug indicator.

## CSV File Format

When processing multiple slides using the `--slide-csv` option, the CSV file must contain the following columns:

### Required Columns

- **Slide**: Path to the WSI file (`.svs`, `.tif` or `.tiff`). A relative path is resolved against the CSV file's folder; if the file is not there but exists relative to the current directory, that is used (older CSVs were written that way)
- **Site Type**: Either `Primary` or `Metastatic`

### Conditionally Required Columns

- **Sex**: Required when **Cancer Subtype** is `Unknown`, because Aeon needs it
  to infer the cancer subtype. Must be `Male` or `Female` in that case.

### Optional Columns

- **Cancer Subtype**: OncoTree code (e.g., `LUAD`, `BRCA`, `COAD`) or subtype name, in any case. Use `Unknown` to let Aeon infer the cancer type.
- **Segmentation Config**: One of `Biopsy`, `Resection`, or `TCGA`. Defaults to `Biopsy` if not specified.
- **Sample ID**: Rows sharing a Sample ID are analysed as **one sample**: their tile features are combined before Aeon and Paladin run, with the first row's Sex, Site Type, Tissue Site and Cancer Subtype (a warning is logged if they differ). A blank Sample ID gives the slide its own sample, named after the file (`_2`, `_3`, ... if that name is taken).
- **IHC Subtype**: Ignored; the column is accepted (and dropped) for compatibility with older CSVs.
- **Sex**: Patient sex for improved Aeon cancer subtype inference. One of `Male`, `Female`, or blank when **Cancer Subtype** is known.
- **Tissue Site**: Primary tissue site for improved Aeon cancer subtype inference. Examples include:
  - `Lung`
  - `Breast`
  - `Colon`
  - `Liver`
  - `Brain`
  - `Lymph Node`
  - `Bone`
  - See `data/tissue_site_original_to_idx.csv` for complete list of supported tissue sites.

### CSV Example

Values are matched case-insensitively. Unlike the web interface, which corrects an
unrecognised value and warns, the CLI stops and lists every unrecognised value, so a
misspelt subtype never silently becomes `Unknown`.

```csv
Slide,Site Type,Cancer Subtype,Segmentation Config,Sex,Tissue Site,Sample ID
/data/slides/lung1.svs,Primary,LUAD,Resection,Male,Lung,
/data/slides/breast1.svs,Primary,BRCA,Biopsy,Female,Breast,
/data/slides/unknown1.svs,Metastatic,Unknown,TCGA,Female,Liver,
```

## Cancer Subtypes

Mosaic uses OncoTree codes to identify cancer subtypes. Common examples include:

- **LUAD**: Lung Adenocarcinoma
- **LUSC**: Lung Squamous Cell Carcinoma
- **BRCA**: Breast Invasive Carcinoma
- **COAD**: Colon Adenocarcinoma
- **READ**: Rectal Adenocarcinoma
- **PRAD**: Prostate Adenocarcinoma
- **SKCM**: Skin Cutaneous Melanoma

For a complete list of supported cancer subtypes, see the [OncoTree website](http://oncotree.mskcc.org/).

When the cancer subtype is set to `Unknown`, Mosaic will use the Aeon model to predict the most likely cancer subtype based on the H&E image features.

### Paladin Biomarker Weights

Paladin predicts a fixed panel of biomarkers for each cancer subtype. Two sets of weights are available:

- **Pan-cancer (ATS), the default:** one model per biomarker, trained jointly on 41 OncoTree codes. It is used for every subtype the ATS models were trained on.
- **Subtype-specific:** the original models, one per subtype and biomarker.

The biomarker panel for a subtype is the same with either setting. Subtypes not covered by the ATS models (AASTR, ASTR, GB, MFH, THPA) always use their subtype-specific models. Choose the weights with the **Paladin Biomarker Weights** option in the web UI, or with `--paladin-weights {ats,subtype}` on the CLI. Paladin results include a `Weights` column showing which models produced each prediction, and results saved in My Results record the setting. `data/paladin_model_map.csv` defines each subtype's panel and subtype-specific weights. `data/paladin_ats_model_map.csv` lists the ATS weights for each (subtype, target) the ATS models cover. It is generated by `scripts/build_paladin_ats_map.py`, and the same file is in the HF model repo.

## Troubleshooting

### HuggingFace Authentication Errors

If you encounter authentication errors when downloading models:

1. Ensure you have access to the PDM-Group on HuggingFace
2. Create a HuggingFace access token with appropriate permissions
3. Set the `HF_TOKEN` environment variable correctly

### Out of Memory Errors

If you encounter GPU out-of-memory errors:

1. Run one analysis at a time on the GPU (the web UI does this automatically on a T4)
2. Process slides sequentially instead of in batch
3. Consider using a GPU with more memory

### Tissue Segmentation Issues

If tissue is not being detected correctly:

1. Try a different segmentation configuration (`Biopsy`, `Resection`, or `TCGA`)
2. Check that the slide file is not corrupted
3. Verify the slide format is supported (e.g., `.svs`, `.tif`)

### Port Already in Use

If the default port 7860 is already in use:

1. Check for running processes: `ss -tuln | grep :7860`
2. Use a different port: `export GRADIO_SERVER_PORT=7861`
3. Or specify the port directly: `mosaic --server-port 7861`

## Makefile Commands

This project includes a Makefile with many useful commands for development, testing, and deployment. You can see all available commands by running:

```bash
make help
```

Here are the main Makefile targets:

### Development Setup
- `make install` - Install production dependencies using uv
- `make install-dev` - Install development dependencies using uv

### Testing
- `make test` - Run unit tests, then integration tests
- `make test-fast` - Run unit tests without coverage (faster)
- `make test-coverage` - Run unit tests with detailed coverage report
- `make test-ui` - Run only UI tests
- `make test-cli` - Run only CLI tests
- `make test-verbose` - Run tests with verbose output and show print statements
- `make test-specific` - Run specific test (usage: `make test-specific TEST=tests/test_cli.py::TestClass::test_method`)
- `make test-integration` - Run the Gradio UI/CLI integration tests, including the Playwright browser tests (real server, mocked models; runs in CI)
- `make test-browser` - Run only the browser tests (`uv run playwright install chromium` first)
- `make test-e2e` / `make test-e2e-headed` - Run end-to-end browser tests (GPU, models and test slide; `--e2e`)
- `make test-e2e-slurm` / `make test-e2e-slurm-firefox` - Submit the end-to-end tests to SLURM
- `make e2e-hf-space` - End-to-end check of the deployed HF Space (needs only Playwright)

#### Golden-value regression tests

`tests/e2e/test_golden.py` pins actual Aeon and Paladin numbers (tolerance 2e-3) on public TCGA slides (plus one internal slide, skipped where it is not available), so any change to dependencies, model weights or the pipeline that shifts results fails. It needs a GPU node:

```bash
pytest tests/e2e/test_golden.py --e2e -v
# after an intended change, re-record and review the diff in tests/e2e/golden/
pytest tests/e2e/test_golden.py --e2e --update-golden
```

### Reproducibility

- **Model weights** are pinned to fixed revisions in `src/mosaic/model_versions.py`; a push to a model repository does not change results until that file is updated.
- **Dependencies:** the Docker image installs exactly `uv.lock` (`uv sync --frozen`) on a digest-pinned base image.
- **Tile subsampling:** slides with more than 20,000 tiles are subsampled with a fixed seed, so the same slide always gives the same result.
- **Provenance:** every result records the code and model versions that produced it (`run_metadata.json` for the CLI, stored with saved web results, and a "Run info" line in the web UI).

### Code Quality
- `make lint` - Run linting checks with pylint
- `make lint-strict` - Run pylint on both src and tests
- `make format` - Format code with black
- `make format-check` - Check code formatting without making changes
- `make quality` - Run all code quality checks

### Application
- `make run-ui` - Launch Gradio web interface
- `make run-ui-public` - Launch Gradio web interface with public sharing
- `make run-single` - Run single slide analysis (usage: `make run-single SLIDE=path/to/slide.svs OUTPUT=output_dir [ARGS="--extra-args"]`)
- `make run-batch` - Run batch analysis from CSV (usage: `make run-batch CSV=settings.csv OUTPUT=output_dir [ARGS="--extra-args"]`)

### Docker
- `make docker-build` - Build Docker image (`mskmind/mosaic:latest`, via `build.sh`; no credentials needed)
- `make docker-build-no-cache` - Build Docker image without cache
- `make docker-run` - Run Docker container (web UI mode)
- `make docker-run-cli` - Run Docker container with mosaic CLI (usage: `make docker-run-cli ARGS="--help"`)
- `make docker-run-single` - Run Docker container (single slide mode, usage: `make docker-run-single SLIDE=path/to/slide.svs [ARGS="--extra-args"]`)
- `make docker-run-batch` - Run Docker container (batch mode, usage: `make docker-run-batch CSV=path/to/slides.csv [ARGS="--extra-args"]`)
- `make docker-shell` - Open shell in Docker container
- `make docker-tag` - Tag Docker image for registry
- `make docker-push` - Push Docker image to registry
- `make docker-clean` - Remove Docker image
- `make docker-prune` - Clean up Docker build cache

### Cleanup
- `make clean` - Remove build artifacts and cache files
- `make clean-outputs` - Remove output files (masks, results CSVs)
- `make clean-all` - Remove all build artifacts, cache, and Docker images

### Model Management
- `make download-models` - Download required models from HuggingFace
- `make gen-pkl-configs`, `make upload-paladin-models`, `make update-model-map`, `make sync-paladin-models` - Paladin model maintenance (`PROJECT=<name>`; see `scripts/sync_paladin_models.py`)

### Documentation
- `make docs-requirements` - Show what needs to be documented

### CI/CD
- `make ci-test` - Run all CI checks (no lint to save time)
- `make ci-test-strict` - Run all CI checks including pylint
- `make ci-docker` - Build Docker image for CI

### Development Utilities
- `make shell` - Open Python shell with project in path
- `make ipython` - Open IPython shell with project in path
- `make notebook` - Start Jupyter notebook server
- `make check-deps` - Check for outdated dependencies
- `make update-deps` - Update dependencies (be careful!)
- `make lock` - Update lock file

### Git Hooks
- `make pre-commit-install` - Install pre-commit hooks
- `make pre-commit-uninstall` - Uninstall pre-commit hooks

### Information
- `make info` - Display project information
- `make version` - Show version information
- `make tree` - Show project directory tree (requires tree command)

### Performance
- `make profile` - Profile a single slide analysis (usage: `make profile SLIDE=path/to/slide.svs`)
- `make benchmark` - Run performance benchmarks

## Telemetry & Privacy

Mosaic collects anonymous usage telemetry to help improve the tool. This section explains what data is collected and how to opt out.

### What Data is Collected

When running on HuggingFace Spaces, Mosaic collects the following telemetry data:

- **Application events**: App start/shutdown, analysis start/complete, heartbeat
- **Analysis metadata**: Number of slides processed, GPU type, duration, success/failure status
- **Error information**: Error types and messages (no personal data or slide content)
- **Configuration**: Segmentation config used, cancer subtype settings (no patient data)
- **HF user info** (Spaces only): HuggingFace username and login status for logged-in users

### What is NOT Collected

- **No slide content**: Images, pixel data, or pathology results are never uploaded
- **No patient data**: No PHI, patient identifiers, or clinical information
- **No file paths**: Local file paths or filenames are not collected
- **No authentication tokens**: API keys and credentials are never logged

### How to Opt Out

Telemetry is **only active on HuggingFace Spaces** and can be disabled:

1. **Environment Variable** (recommended):
   ```bash
   export MOSAIC_TELEMETRY_ENABLED=false
   ```

2. **Local installations**: Telemetry is automatically disabled for local/Docker deployments

### Data Storage

- Telemetry data is stored in a private HuggingFace dataset (if configured)
- Data is used only for improving Mosaic's performance and user experience
- No telemetry data is shared with third parties

### Telemetry Reports

A reporting script is included to generate usage summaries from collected telemetry data:

```bash
# Full report (all time)
python scripts/telemetry_report.py /path/to/telemetry

# Daily report for yesterday
python scripts/telemetry_report.py /path/to/telemetry --daily

# Report for a specific date
python scripts/telemetry_report.py /path/to/telemetry --date 2026-01-20

# Pull data from HuggingFace Dataset and generate report
python scripts/telemetry_report.py --hf-repo PDM-Group/mosaic-telemetry

# HTML format for email
python scripts/telemetry_report.py /path/to/telemetry --format html

# Email report (skip if no data)
python scripts/telemetry_report.py /path/to/telemetry --daily --email team@example.com --skip-empty
```

Reports include the following sections:

- **Cost Summary**: App uptime, active vs idle time, estimated cost at the configured hourly rate
- **Usage Summary**: Analysis counts, slides processed, breakdowns by site type and segmentation config
- **User Summary**: Logged-in vs anonymous user counts, per-user analysis and slide totals
- **Resource Summary**: Total processing time, tile counts, peak GPU memory
- **Failures**: Error type counts and recent failure messages

Example output:

```
============================================================
MOSAIC TELEMETRY REPORT for 2026-02-05
============================================================
Generated: 2026-02-06T12:00:00Z

=== COST SUMMARY ===
App sessions: 1
Total uptime: 10.00 hours
  - Active analysis: 0.26 hrs (2.6%)
  - Idle time: 9.74 hrs (97.4%)
Estimated cost: $4.00 (@ $0.4/hr)
Cost per analysis: $1.00

=== USAGE SUMMARY ===
Analyses started: 4
Analyses completed: 4
Successful analyses: 4
Total slides processed: 11
Unique sessions: 4
Average analysis duration: 231.4s

=== USER SUMMARY ===
Logged-in users: 3
Anonymous sessions: 1

By user:
  dr_smith: 2 analyses, 5 slides
  onc_research_lab: 1 analyses, 5 slides

=== RESOURCE SUMMARY ===
Total slide processing time: 0.26 hours
Total tiles processed: 68,055
Peak GPU memory: 14.10 GB

=== NO FAILURES ===

============================================================
```

For automated daily reports, add a cron entry. Set `SMTP_FROM` to a real
address that is allowed to post to the recipient; mailing lists often silently
drop mail from the placeholder default sender (`mosaic-telemetry@noreply.local`):

```
0 8 * * * SMTP_FROM=you@example.com python /app/scripts/telemetry_report.py /data/telemetry --daily --email team@example.com --skip-empty
```

### Transparency

- Full telemetry implementation is in `src/mosaic/telemetry/`
- Review `src/mosaic/telemetry/events.py` to see exactly what is logged
- All telemetry code is open source and auditable

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to this project.

## Architecture

For detailed information about the code structure and module organization, see [ARCHITECTURE.md](ARCHITECTURE.md).

## License

Mosaic is provided by Memorial Sloan Kettering Cancer Center under the [Terms of Use](TERMS.md) (the governing text is [LICENSE](LICENSE)); it is not open-source software. In short (the LICENSE text governs):

- Academic research and non-commercial use only. Commercial use, including use in a commercial product, service or setting, requires MSK's express written permission and a license.
- Not for diagnosis, treatment, patient care, or reports in a medical, laboratory or hospital setting.
- No redistribution or sharing of the content with third parties, for any purpose, and no publication of the content or of results obtained with it, without MSK's express written permission; no copies, modifications or derivative works for any commercial purpose.
- Do not submit personally identifiable information (PII) or protected health information (PHI).
