# CLAUDE.md - AI Assistant Guide for Mosaic

**Last Updated**: 2026-12-03
**Repository**: Mosaic - H&E Whole Slide Image Cancer Subtype and Biomarker Inference

This document provides AI assistants with comprehensive information about the Mosaic codebase structure, development workflows, and key conventions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Key Technologies](#key-technologies)
- [Development Workflows](#development-workflows)
- [Code Organization](#code-organization)
- [Testing Conventions](#testing-conventions)
- [CI/CD Pipelines](#cicd-pipelines)
- [Common Tasks](#common-tasks)
- [Important Patterns](#important-patterns)
- [Environment Setup](#environment-setup)
- [Git Workflow](#git-workflow)
- [Critical Files Reference](#critical-files-reference)

---

## Project Overview

**Mosaic** is a production-grade deep learning pipeline for analyzing H&E whole slide images (WSIs) to predict:

1. **Cancer Subtypes** using the Aeon model (100+ cancer types)
2. **Biomarkers** using the Paladin model suite (default: pan-cancer Paladin-ATS weights; subtype-specific weights selectable)

### Key Features

- **Multi-interface**: Web UI (Gradio), CLI (single/batch), programmatic API
- **Hardware-aware**: Auto-detects ZeroGPU (H100), T4, or standard GPUs
- **Batch optimization**: Models loaded once and reused across slides (1.25x-1.45x speedup)
- **Reproducible**: pinned dependencies (`uv.lock`) and model revisions, seeded tile subsampling, provenance recorded with every result, golden-value tests
- **Production-ready**: Docker image (HF Spaces Docker SDK), supervised web UI with `/healthz`, shared-GPU queue, comprehensive testing

### Technology Stack

- **Language**: Python 3.10-3.11
- **Package Manager**: `uv` (Astral)
- **Web Framework**: Gradio 5.x (`>=5.49,<6`; 5.50.0 in `uv.lock`)
- **Deep Learning**: PyTorch (`>=2.0,<2.11`), Lightning 2.6+
- **WSI Processing**: Mussel (tissue segmentation, feature extraction, and WSI reading via its backend, tiffslide by default)
- **Models**: CTransPath, Optimus (feature extraction), Aeon (subtyping), Paladin (biomarkers)

---

## Repository Structure

```
mosaic/
├── src/mosaic/                     # Main application code
│   ├── launcher.py                # `mosaic` console script: supervisor or gradio_app
│   ├── supervisor.py              # Runs the web UI as a child process, restarts it
│   ├── gradio_app.py              # Mode routing (single slide / batch / web UI)
│   ├── cli/
│   │   ├── args.py               # Argument parser
│   │   ├── validation.py         # Checks slides, CSV and settings before models load
│   │   └── runners.py            # Single-slide and batch CLI runs (+ run_metadata.json)
│   ├── analysis.py                # Core slide analysis pipeline
│   ├── model_manager.py           # ModelCache: load-once model caching
│   ├── model_download.py          # HF model/metadata download + subtype maps
│   ├── model_versions.py          # Pinned HF model revisions
│   ├── data_directory.py          # Model data / TCGA cache path management
│   ├── settings.py                # Slide settings (no Gradio); Paladin weights ats|subtype
│   ├── hardware.py                # GPU detection & hardware-specific defaults
│   ├── health.py                  # /healthz, CUDA probe, wedged-run watchdog, release_memory
│   ├── gpu_queue.py               # FIFO GPU slots, queue position/ETA, one run per user
│   ├── run_control.py             # Cancel / closed tab / time limits (tqdm hook)
│   ├── maintenance.py             # Reaps stale per-session folders
│   ├── slide_validation.py        # Rejects unreadable uploaded slides
│   ├── build_info.py              # Code/model provenance for results
│   ├── tcga.py                    # TCGA/GDC slide fetch + results cache
│   ├── user_storage.py            # Per-user slide storage + quota (HF Spaces)
│   ├── user_results.py            # Per-user saved results (HF Spaces)
│   ├── telemetry/                 # Usage/cost/failure telemetry (web UI only)
│   ├── inference/                 # Model inference modules
│   │   ├── aeon.py               # Cancer subtype prediction
│   │   ├── paladin.py            # Biomarker prediction
│   │   └── data.py               # Inference data structures, seeded tile subsampling
│   └── ui/                        # Web interface modules
│       ├── app.py                # Gradio interface, /healthz route
│       ├── pipeline.py           # analyze_slides() generator, model/subtype state
│       ├── user_tabs.py          # My Files / My Results tabs
│       ├── oauth.py              # HF OAuth flow for the Docker SDK Space
│       └── utils.py              # UI utilities (OncoTree, settings validation)
│
├── tests/                          # Unit tests (pytest; gradio, mussel, HF hub mocked)
│   ├── conftest.py                # Pytest configuration & mocks
│   ├── test_*.py                  # Unit tests per module
│   ├── benchmark_*.py             # Performance benchmarks
│   ├── inference/                 # Inference module tests
│   ├── telemetry/                 # Telemetry tests
│   └── e2e/                       # GPU end-to-end + golden-value tests (--e2e)
│
├── integration/                    # Real Gradio server, models mocked (make test-integration)
│   └── ui/                        # Playwright browser tests of the real UI (make test-browser)
│
├── scripts/                        # Utility scripts (see scripts/README.md)
│   ├── deploy_hf_space.sh         # Deploy current commit to an HF Space remote
│   ├── hf_space_e2e.py            # Scheduled e2e health check of the live Space
│   ├── build_paladin_ats_map.py   # Generates data/paladin_ats_model_map.csv
│   ├── sync_paladin_models.py     # Paladin model upload / model-map sync
│   └── ...                        # Aeon export/verification, telemetry report, SLURM e2e
│
├── data/                          # Model metadata & mappings
│   ├── paladin_model_map.csv     # Cancer subtype → panel + subtype-specific models
│   ├── paladin_ats_model_map.csv # (subtype, target) → Paladin-ATS models
│   ├── sex_original_to_idx.csv
│   ├── tissue_site_original_to_idx.csv
│   └── metadata/                  # Model-specific metadata
│
├── .github/workflows/             # CI/CD automation
│   ├── tests.yml                 # Unit + integration tests (Python 3.10, 3.11)
│   ├── code-quality.yml          # Black & Pylint checks
│   └── docker.yml                # Docker build, smoke tests, push to GHCR/Docker Hub
│
├── pyproject.toml                 # Project configuration (uv)
├── uv.lock                        # Locked dependency versions
├── Makefile                       # Development commands
├── Dockerfile                     # Container definition (single stage, digest-pinned base)
├── mosaic-docker                  # CLI wrapper for running the image
├── app.py                         # Gradio-SDK/ZeroGPU entry point (not used by the Docker Space)
├── requirements.txt               # Dependencies for the Gradio-SDK path (app.py)
├── README.md                      # User documentation
├── ARCHITECTURE.md                # Code organization guide
├── CONTRIBUTING.md                # Developer guide
```

### Source Code Organization

**Module Hierarchy:**
```
mosaic.launcher:main()               # `mosaic` console script
  ├── supervisor.supervise()         # if MOSAIC_SUPERVISE=1 and a UI launch
  │     └── python -m mosaic.gradio_app (child, restarted on abnormal exit)
  └── gradio_app.main()              # otherwise
        ├── download_metadata() / download_and_process_models() [model_download]
        ├── cli.runners.run_single_slide() / run_batch()
        │     └── analyze_slide() [analysis]
        │           ├── segment_tissue() [mussel]
        │           ├── get_features() [CTransPath, Optimus; mussel]
        │           ├── filter_features() [Marker Classifier; mussel]
        │           ├── run_aeon() [inference]
        │           └── run_paladin() [inference]
        └── launch_gradio() [ui.app]
              ├── analyze_slides() [ui.pipeline] → gpu_queue, run_control, analyze_slide()
              └── validate_settings() [ui.utils]
```

---

## Key Technologies

### Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `gradio[oauth]` | >=5.49.0,<6.0.0 (5.50.0 locked) | Web UI framework (6.x avoided: gr.Dataframe bugs) |
| `torch` | >=2.0.0,<2.11 (uv override; 2.10.0 locked) | Deep learning backend |
| `lightning` | >=2.6.0 | PyTorch trainer |
| `mussel-pathology[torch-gpu]` | git tag v1.6.0 | Tissue segmentation, feature extraction, WSI reading |
| `paladin` | git commit 3686f49 | Biomarker prediction models |
| `huggingface-hub` | (via deps) | Model downloading |
| `loguru` | >=0.7.3 | Enhanced logging |

### Development Dependencies

| Package | Purpose |
|---------|---------|
| `black` (==25.12.0) | Code formatting (PEP 8) |
| `pylint` | Linting |
| `pytest` | Test framework |
| `pytest-cov` | Coverage reporting |
| `pytest-mock` | Test mocking |
| `pytest-timeout` | Timeouts for SLURM e2e runs |
| `playwright`, `pytest-playwright` | Browser e2e tests |

### Git Dependencies (public)

Both git dependencies are public HTTPS repositories pinned to exact revisions in
`[tool.uv.sources]`; `uv.lock` records the resolved commits. No SSH key or
GitHub token is needed to install or to build the Docker image.

1. **Paladin**: `https://github.com/kmboehm/paladin.git`, commit `3686f49e8cfe709694905056ccb39f8c9ea9f95b`
2. **Mussel** (`mussel-pathology`): `https://github.com/pathology-data-mining/Mussel.git`, tag `v1.6.0`

**Installation:**
```bash
uv sync                 # local dev (exact versions from uv.lock)
docker build -t mosaic .   # Docker image (runs `uv sync --frozen --no-dev`)
```

---

## Development Workflows

### Makefile Targets

The Makefile is the primary interface for development tasks (`make help` lists all). Key targets:

#### Installation & Setup
```bash
make install            # Production dependencies only
make install-dev        # Production + development dependencies
```

#### Testing (Most Common)
```bash
make test               # Unit tests (tests/) then integration tests (integration/)
make test-fast          # Unit tests without coverage
make test-coverage      # Unit tests, coverage + HTML report (CI)
make test-integration   # Real Gradio server, models mocked, incl. browser tests (CI)
make test-browser       # Playwright browser tests only (integration/ui/)
make test-ui            # UI component tests only
make test-cli           # CLI routing tests only
make test-verbose       # With print statements (-s flag)
make test-specific TEST=tests/test_file.py::test_name  # Single test
make test-e2e           # GPU end-to-end tests (tests/e2e, --e2e)
make test-e2e-slurm     # Submit e2e tests to SLURM
make e2e-hf-space       # E2e check of the deployed HF Space (Playwright only)
```

#### Code Quality
```bash
make format             # Auto-format with black
make format-check       # Check formatting (CI-safe)
make lint               # Pylint on src/mosaic/
make lint-strict        # Pylint on src/ + tests/
make quality            # format-check + lint
```

#### Running the Application
```bash
make run-ui                                    # Launch web interface
make run-ui-public                             # Web UI with public sharing
make run-single SLIDE=path.svs OUTPUT=dir/     # Single slide CLI
make run-batch CSV=settings.csv OUTPUT=dir/    # Batch processing CLI
```

#### Docker Workflows
```bash
make docker-build       # Build mskmind/mosaic:latest via ./build.sh (no credentials needed)
make docker-run         # Run web UI container
make docker-run-single SLIDE=path.svs   # Single slide in a container
make docker-shell       # Interactive shell in container
make docker-push        # Tag and push to $(DOCKER_REGISTRY)
make docker-prune       # Clean build cache
```

#### Development Utilities
```bash
make shell              # Python REPL
make ipython            # IPython REPL
make notebook           # Jupyter notebook
make check-deps         # List outdated dependencies
make profile SLIDE=path.svs  # Profile single slide analysis
make benchmark          # Performance benchmarks
```

#### Git Hooks
```bash
make pre-commit-install    # Install hooks (format-check + test-fast)
make pre-commit-uninstall  # Remove hooks
```

### Quick Reference

**Most Common Development Commands:**
1. `make install-dev` - Set up environment
2. `make format` - Format code before committing
3. `make test-fast` - Quick validation
4. `make test-coverage` - Before PR submission
5. `make run-ui` - Test web interface locally

---

## Code Organization

### Architecture Principles

1. **Separation of Concerns**: UI, analysis, and CLI logic are in separate modules
2. **Hardware Abstraction**: `hardware.py` provides centralized GPU detection
3. **Model Caching**: `model_manager.py` implements load-once-reuse-many pattern
4. **Batch Optimization**: Automatic batch mode for multi-slide processing
5. **Backward Compatibility**: `analyze_slide()` takes an optional `model_cache`; without one it loads models itself
6. **Reproducibility**: pinned model revisions, seeded tile subsampling, provenance with every result

### Key Modules

#### `src/mosaic/launcher.py` + `supervisor.py` - Entry Point & Supervision
- The `mosaic` console script is `mosaic.launcher:main` (pyproject). It is import-light on purpose.
- If `MOSAIC_SUPERVISE=1` (set in the Dockerfile) and argv is a UI launch (no `--slide-path`, `--slide-csv`, `--download-models-only`, `--version`, `--help`), it runs `supervisor.supervise()`; otherwise it calls `mosaic.gradio_app:main`.
- The supervisor runs the UI as a child (`python -m mosaic.gradio_app`), restarts it on abnormal exit with backoff (gives up after more than 5 restarts in 30 min; exit 0 and usage errors (exit 2) are not restarted), forwards SIGTERM/SIGINT, and reaps orphaned processes when it is PID 1.
- `python -m mosaic.gradio_app` (Makefile `run-*` targets) and `app.py` bypass the supervisor.

#### `src/mosaic/health.py` - Self-Healing
- `/healthz` (mounted in `ui/app.py`) returns `ok` (200) or `unhealthy` (503) with GPU queue state, memory and `mosaic_commit`.
- Marks the process unhealthy after a fatal CUDA error (`cuda_usable()` probe) or a wedged analysis (no progress for `MOSAIC_WEDGED_MINUTES`, default 60); under the supervisor the process then exits and is restarted.
- `release_memory()` returns freed host heap memory to the OS (`gc.collect()` + glibc `malloc_trim`) after analyses.

#### `src/mosaic/gpu_queue.py` + `run_control.py` - Sharing the GPU (web UI)
- `gpu_queue`: FIFO admission with `DEFAULT_CONCURRENCY_LIMIT` slots (1 on T4), at most `MOSAIC_MAX_GPU_WAITING` (10) waiting; waiters see queue position and an ETA; one GPU run per user (owner). Cached TCGA results skip the queue.
- `run_control`: `RunControl` checked at each pipeline stage and on every tqdm step (hook on `gradio.helpers.Progress.__next__`); raises `AnalysisStopped` on Cancel, closed tab, or time limits.
- Limits (defaults apply on HF Spaces only; `0` disables): `MOSAIC_MAX_RUN_MINUTES` (90), `MOSAIC_MAX_SAMPLE_MINUTES` (45), `MOSAIC_MAX_SLIDES_PER_RUN` (10). Other knobs: `MOSAIC_SESSION_TTL_HOURS` (12, `maintenance.py`), `MOSAIC_MAX_UPLOAD_SIZE` (`5gb`). See README "Sharing the GPU".

#### Other Supporting Modules
- `maintenance.py` - deletes stale per-session result folders and temporary slide folders (never per-user storage)
- `slide_validation.py` - opens uploads with Mussel's WSI backend and decodes a region; rejects unreadable files
- `build_info.py` - provenance (Mosaic version/commit, image tag/digest, Mussel/Paladin/torch versions, model revisions, tile cap and seed, Paladin weights) for every result; CLI runs write `run_metadata.json`
- `model_versions.py` - pinned revisions of `PDM-Group/paladin-aeon-models` and `bioptimus/H-optimus-0`
- `model_download.py` - downloads models/metadata at the pinned revisions and builds cancer-subtype maps
- `settings.py` - settings constants/loading/normalization with no Gradio import; `PALADIN_WEIGHTS = ("ats", "subtype")`, default `ats`
- `tcga.py` - fetches TCGA slides from GDC by UUID/barcode, caches slides and results
- `user_storage.py` / `user_results.py` - per-user ephemeral slide storage (quota) and saved results on HF Spaces
- `telemetry/` - usage, cost and failure events (web UI only)
- `cli/args.py`, `cli/validation.py`, `cli/runners.py` - CLI parser, input validation (before any model loads) and single-slide/batch runners

#### `src/mosaic/hardware.py` - Hardware Detection
**Purpose**: Centralized GPU detection and configuration

**Exports:**
- `IS_ZEROGPU` - True if running on HuggingFace ZeroGPU (H100)
- `IS_T4_GPU` - True if running on NVIDIA T4
- `IS_HF_SPACES` - True if `SPACE_ID` is set
- `GPU_TYPE` - Human-readable GPU name
- `DEFAULT_BATCH_SIZE` - Hardware-appropriate batch size
- `DEFAULT_NUM_WORKERS` - Hardware-appropriate worker count for tile extraction
- `DEFAULT_CONCURRENCY_LIMIT` - GPU slots (1 on T4, 8 otherwise)
- `spaces` - Decorator for ZeroGPU allocation (no-op if not available)

Tile feature extraction (CTransPath/Optimus) uses hardware-specific workers; the
Aeon/Paladin DataLoaders use `num_workers=0` because features are already in memory.

**Pattern:**
```python
from mosaic.hardware import IS_T4_GPU, DEFAULT_BATCH_SIZE, spaces

if IS_T4_GPU:
    # Use aggressive memory management
    batch_size = DEFAULT_BATCH_SIZE
```

#### `src/mosaic/model_manager.py` - Model Lifecycle
**Purpose**: Pre-load and cache models for batch processing

**Key API:**
```python
class ModelCache:
    def cleanup_paladin(self) -> None: ...   # drop cached Paladin models
    def cleanup(self) -> None: ...           # release all models / GPU memory

def load_all_models(use_gpu=True, aggressive_memory_mgmt=None) -> ModelCache:
    """Load core models once (CTransPath, Optimus, Marker Classifier, Aeon)"""

def load_paladin_model_for_inference(cache: ModelCache, model_path: Path):
    """Load one Paladin model on demand (T4: fresh each time; others: cached)"""
```

**Memory Management** (`aggressive_memory_mgmt=None` auto-detects from `IS_T4_GPU`):
- **T4 GPU**: Aggressive cleanup (Paladin models loaded/deleted per inference)
- **Other GPUs**: Caching strategy (Paladin models cached for reuse)

#### `src/mosaic/analysis.py` - Core Pipeline
**Purpose**: Orchestrate slide analysis workflow

**Main Functions:**
- `analyze_slide(..., model_cache=None)` - One slide; uses pre-loaded models when `model_cache` is given (the former `analyze_slide_with_models()` was merged into it)
- `extract_slide_features()` / `run_inference_from_features()` - Feature extraction and inference as separate steps (used for multi-slide samples)

**Data Flow:**
```
WSI → Tissue Segmentation (Mussel) → CTransPath Features →
Marker Classification → Optimus Features → Aeon (Subtypes) → Paladin (Biomarkers)
```

#### `src/mosaic/ui/app.py` + `ui/pipeline.py` - Web Interface
**Purpose**: Gradio web UI

**Key Functions:**
- `launch_gradio()` (`ui/app.py`) - Builds the UI, mounts `/healthz`, starts the watchdog
- `analyze_slides()` (`ui/pipeline.py`, re-exported by `ui/app.py`) - Analyze event generator: GPU queue, cancel/time limits, batch vs single
- `set_cancer_subtype_maps()` (`ui/pipeline.py`) - Global cancer subtype mapping management

**Automatic Batch Detection** (in `analyze_slides()`): with more than one slide,
models are loaded once via `load_all_models()`; on T4 a global model cache is reused across runs.

#### `src/mosaic/ui/utils.py` - UI Utilities
**Key Functions:**
- `validate_settings()` - Settings validation with Gradio warnings (wraps `settings.normalize_settings()`)
- `load_settings()` - Parse CSV configuration (defined in `settings.py`, re-exported)
- `get_oncotree_code_name()` - OncoTree API integration (with caching)
- `create_user_directory()` - Session directory management

#### `src/mosaic/inference/` - Model Inference

**`aeon.py` - Cancer Subtype Prediction:**
- `run()` - Loads the model each time
- `run_with_model()` - Uses a pre-loaded model

**`paladin.py` - Biomarker Prediction:**
- `run()` - Loads models each time
- `run_with_models()` - Uses the `ModelCache`
- Weights: `ats` (pan-cancer Paladin-ATS, default) or `subtype`; results have a `Weights` column

**`data.py` - Data Structures:**
- `SiteType` enum (Primary/Metastatic)
- `TileFeatureTensorDataset` (PyTorch Dataset)
- `CANCER_TYPE_TO_INT_MAP` (100+ cancer types)
- `DEFAULT_N_MAX_TILES = 20000`, `TILE_SUBSAMPLE_SEED = 0` - slides with more tiles are subsampled with a fixed seed

---

## Testing Conventions

### Test Organization

**Framework**: pytest with coverage reporting

**Configuration** (`pyproject.toml`):
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --cov=src/mosaic --cov-report=term-missing"
```

### Test Categories

| Category | Location | Purpose |
|----------|----------|---------|
| **Unit Tests** | `tests/test_*.py`, `tests/inference/`, `tests/telemetry/` | Component isolation (gradio, mussel, HF hub mocked in `tests/conftest.py`) |
| **Integration Tests** | `integration/` | Real Gradio server, models mocked; `make test-integration` (runs in CI) |
| **Browser Tests** | `integration/ui/` | Playwright drives the real UI in Chromium (analysis, GDC fetch and storage faked in `integration/ui/conftest.py`); any JavaScript error fails a test; `make test-browser`; needs `uv run playwright install chromium`, skipped without it except in CI |
| **End-to-End Tests** | `tests/e2e/` | Real models on a GPU; need `--e2e` (`make test-e2e`, `make test-e2e-slurm`) |
| **Golden-Value Tests** | `tests/e2e/test_golden.py` | Pin Aeon/Paladin outputs (tolerance 2e-3) on public TCGA slides plus one internal slide (skipped if absent); `--e2e`, re-record with `--update-golden` |
| **Regression Tests** | `tests/test_regression_single_slide.py` | Backward compatibility |
| **Benchmarks** | `tests/benchmark_batch_performance.py` | Performance validation |

### Key Testing Patterns

#### Mocking Heavy Dependencies

**`tests/conftest.py`** provides mocks for:
- `mussel` - Tissue segmentation & feature extraction
- `huggingface_hub` - Model downloading
- `gradio` - UI components (with visibility tracking)

**Example:**
```python
# Tests run WITHOUT downloading models or processing real slides
@pytest.fixture
def mock_mussel_segment(monkeypatch):
    """Mock tissue segmentation to return fake coordinates"""
    def mock_segment(*args, **kwargs):
        return (fake_coords, fake_attrs)
    monkeypatch.setattr("mosaic.analysis.segment_tissue", mock_segment)
```

#### Testing Without GPU

Unit and integration tests are designed to run **without GPU access** (only `tests/e2e/`, gated by `--e2e`, needs a GPU):
```python
# Good: Mock model loading
def test_analysis(mock_aeon_model, mock_paladin_model):
    result = analyze_slide(slide_path, settings)
    assert result is not None

# Bad: Requires actual GPU and models
def test_analysis():
    result = analyze_slide(slide_path, settings)  # Will fail in CI
```

### Running Tests

```bash
# Unit tests (with coverage) then integration tests
make test

# Fast (unit tests, no coverage)
make test-fast

# Integration tests (real Gradio server, mocked models)
make test-integration

# Golden-value tests (GPU node)
pytest tests/e2e/test_golden.py --e2e -v

# Specific test
make test-specific TEST=tests/test_cli.py::test_single_slide_mode

# With print statements
make test-verbose

# Coverage report with HTML
make test-coverage
# Open htmlcov/index.html to view
```

### Writing New Tests

**Template:**
```python
"""Test module for [component name]."""
import pytest
from mosaic.module import function_to_test


def test_basic_functionality(mock_dependency):
    """Test [describe what is being tested]."""
    # Arrange
    input_data = ...

    # Act
    result = function_to_test(input_data)

    # Assert
    assert result == expected_output


def test_error_handling():
    """Test error handling for invalid input."""
    with pytest.raises(ValueError, match="expected error message"):
        function_to_test(invalid_input)
```

---

## CI/CD Pipelines

### GitHub Actions Workflows

#### 1. **Tests** (`.github/workflows/tests.yml`)
**Triggers**: Push to main/dev, PRs to main/dev, manual dispatch

**Matrix**: Python 3.10, 3.11

**Steps:**
1. Checkout with full history
2. Install Python & uv
3. Install dependencies: `uv lock --check` (lock must match pyproject) then `uv sync --locked`
4. Run `make test-coverage` (unit tests)
5. Install Chromium (`uv run playwright install --with-deps chromium`, cached) and run `make test-integration` (real Gradio server, mocked models, browser tests; screenshots of failed browser tests are uploaded)
6. Upload coverage to Codecov and HTML coverage report as an artifact (Python 3.10 only)

**Secrets referenced:**
- `HF_TOKEN` - HuggingFace API access
- `CODECOV_TOKEN` - Coverage reporting (optional)

#### 2. **Code Quality** (`.github/workflows/code-quality.yml`)
**Checks:**
- `format-check` - Black formatting validation (blocking)
- `lint` - Pylint checks (informational, non-blocking)

#### 3. **Docker Build & Push** (`.github/workflows/docker.yml`)
**Triggers**: Push to main/dev, `v*` tags, PRs to main, manual dispatch

**Smoke tests** (on a locally built image, before pushing):
- `mosaic --help`; imports of `paladin`, `mussel`, `torch` and the inference modules
- the `mosaic-docker` wrapper against the image
- the image's default command (supervised UI) must answer `/healthz` with `"status":"ok"` and stop within 45 s of `docker stop`

**Registries** (pushes skipped for PRs):
- **GitHub Container Registry** (ghcr.io) - All pushed branches and tags
- **Docker Hub** (docker.io/mskmind/mosaic) - Main branch only (`latest`, semver, sha tags)

**GHCR Tags:**
- branch name (`main`, `dev`)
- `pr-123` - Pull request builds (built, not pushed)
- `sha-abc1234` - Git commit SHA
- `1.2.3` / `1.2` - From `v1.2.3` tags

**Secrets referenced:**
- `GITHUB_TOKEN` - GHCR login (provided by Actions)
- `DOCKER_HUB_USERNAME`, `DOCKER_HUB_TOKEN` - Docker Hub login (main only)

**Build Process:** no SSH key or token is needed (all dependencies are public).
Build args `GIT_SHA`, `IMAGE_TAG`, `IMAGE_DIGEST` are recorded in the image for provenance.

### Pre-commit Hooks

Install local pre-commit hooks:
```bash
make pre-commit-install
```

**Runs on commit:**
1. `make format-check` - Verify formatting
2. `make test-fast` - Quick validation

---

## Common Tasks

### Task 1: Add a New Feature

**Steps:**
1. **Create feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Implement changes**
   - Follow existing code organization (UI in `ui/`, analysis in `analysis.py`, etc.)
   - Add type hints where appropriate
   - Use `loguru` logger for logging

3. **Write tests**
   ```bash
   # Create test file
   touch tests/test_your_feature.py

   # Follow existing test patterns
   # Mock heavy dependencies (models, mussel, etc.)
   ```

4. **Format and validate**
   ```bash
   make format        # Auto-format
   make test-fast     # Quick validation
   make lint          # Check code quality
   ```

5. **Run full test suite**
   ```bash
   make test-coverage
   ```

6. **Commit and push**
   ```bash
   git add .
   git commit -m "Add [feature description]"
   git push origin feature/your-feature-name
   ```

### Task 2: Fix a Bug

**Steps:**
1. **Reproduce the bug**
   ```bash
   make run-ui  # Or make run-single SLIDE=... OUTPUT=...
   ```

2. **Write regression test first** (TDD approach)
   ```python
   def test_bug_fix():
       """Test that [bug] is fixed."""
       result = buggy_function(problematic_input)
       assert result == expected_correct_output
   ```

3. **Fix the bug**
   - Modify relevant module
   - Ensure test passes

4. **Validate**
   ```bash
   make test-specific TEST=tests/test_bug_fix.py::test_bug_fix
   make test-fast  # Ensure no regressions
   ```

### Task 3: Update Dependencies

**Check for outdated packages:**
```bash
make check-deps
```

**Update specific package:**
```bash
# Edit pyproject.toml to change version constraint
# Then regenerate lock file
make lock
```

**Update all dependencies:**
```bash
make update-deps  # CAUTION: May break compatibility
make test          # Validate everything still works
```

### Task 4: Profile Performance

**Profile single slide:**
```bash
make profile SLIDE=test_slides/example.svs
```

**Run benchmarks:**
```bash
make benchmark
```

**Custom profiling:**
```bash
python -m cProfile -o profile.stats -m mosaic.gradio_app --slide-path slide.svs --output-dir output/
python -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumulative'); p.print_stats(30)"
```

### Task 5: Build and Test Docker Image

**Build locally:**
```bash
make docker-build
```

**Run container (web UI):**
```bash
make docker-run
```

**Run container (single slide):**
```bash
make docker-run-single SLIDE=path/to/example.svs   # mounts the slide's directory
```

**Interactive debugging:**
```bash
make docker-shell   # mounts ./data at /mnt/data (read-only) and ./output at /mnt/output
# Inside container:
mosaic --slide-path /mnt/data/slide.svs --output-dir /mnt/output
```

### Task 6: Download Models

**Download all models:**
```bash
make download-models
```

**Or via CLI:**
```bash
mosaic --download-models-only
```

**Models are cached to** (downloaded at the revisions pinned in `model_versions.py`):
- `$HF_HOME/hub/` (if HF_HOME set)
- `~/.cache/huggingface/hub/` (default)

To update model weights: upload them, set the new commit SHA in
`src/mosaic/model_versions.py`, re-run `tests/e2e/test_golden.py --e2e`, and
re-baseline with `--update-golden` only if the change is intended.

---

## Important Patterns

### Pattern 1: Hardware-Aware Batch Sizing

**Always use hardware detection for GPU operations:**

```python
from mosaic.hardware import IS_T4_GPU, IS_ZEROGPU, DEFAULT_BATCH_SIZE

if IS_ZEROGPU:
    batch_size = 128
    num_workers = 0
elif IS_T4_GPU:
    batch_size = 64
    num_workers = 4
else:
    batch_size = 64
    num_workers = 8
```

**Never hardcode batch sizes or worker counts.**

### Pattern 2: Model Caching for Batch Processing

**Original (single slide):**
```python
def analyze_slide(slide_path, settings):
    # Load models each time
    aeon_model = load_aeon_model()
    # ... process ...
    return results
```

**Batch-optimized** (as in `cli/runners.py:run_batch`):
```python
from mosaic.model_manager import load_all_models

# Load models ONCE
model_cache = load_all_models(use_gpu=True, aggressive_memory_mgmt=None)
try:
    for slide in slides:
        # Reuse pre-loaded models
        analyze_slide(slide_path, ..., model_cache=model_cache)
finally:
    model_cache.cleanup()  # Always cleanup
```

### Pattern 3: Gradio Component Visibility

**Use update() for dynamic UI:**
```python
import gradio as gr

def on_upload(files):
    if len(files) > 1:
        return gr.update(visible=True)  # Show batch options
    else:
        return gr.update(visible=False)  # Hide batch options

# In interface definition
with gr.Column(visible=False) as batch_column:
    batch_options = gr.Checkbox(label="Batch Options")

upload_button.upload(on_upload, inputs=files, outputs=batch_column)
```

### Pattern 4: Error Handling with Logging

**Use loguru for structured logging:**
```python
from loguru import logger

def risky_operation(input_data):
    try:
        logger.info(f"Starting operation with {len(input_data)} items")
        result = process(input_data)
        logger.success(f"Operation completed successfully")
        return result
    except ValueError as e:
        logger.error(f"Validation failed: {e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error during operation: {e}")
        raise
```

**Never use print() for logging in production code.**

### Pattern 5: Backward Compatibility

**When adding an optimization, keep existing call signatures working:**

```python
# analyze_slide() gained an optional model_cache instead of a parallel function
# (the earlier analyze_slide_with_models() was merged into it).
def analyze_slide(slide_path, seg_config, site_type, sex, tissue_site,
                  cancer_subtype, cancer_subtype_name_map, ...,
                  model_cache=None, ...):
    """model_cache=None: load models for this slide (original behaviour).
    model_cache given: reuse pre-loaded models (batch)."""
```

**Key: new behaviour is opt-in through optional arguments; existing callers are unaffected.**

### Pattern 6: Configuration via Environment Variables

**Respect environment variables:**
```python
import os

# HuggingFace token
HF_TOKEN = os.environ.get("HF_TOKEN")

# HuggingFace cache directory
HF_HOME = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

# Data directory
DATA_DIR = os.environ.get("MOSAIC_DATA_DIR", "./data")

# Gradio server configuration
SERVER_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
```

Other `MOSAIC_*` variables read by the code: `MOSAIC_SUPERVISE` (Dockerfile sets `1`),
`MOSAIC_MAX_RUN_MINUTES`, `MOSAIC_MAX_SAMPLE_MINUTES`, `MOSAIC_MAX_SLIDES_PER_RUN`,
`MOSAIC_MAX_GPU_WAITING`, `MOSAIC_WEDGED_MINUTES`, `MOSAIC_SESSION_TTL_HOURS`,
`MOSAIC_MAX_UPLOAD_SIZE`, `MOSAIC_USER_STORAGE_QUOTA_GB`, `MOSAIC_TCGA_CACHE_DIR`,
`MOSAIC_TCGA_CACHE_HF_REPO`, `MOSAIC_GDC_DOWNLOAD_TIMEOUT`, `MOSAIC_TELEMETRY_*`,
and the build-provenance variables `MOSAIC_BUILD_SHA`, `MOSAIC_IMAGE_TAG`, `MOSAIC_IMAGE_DIGEST`.

### Pattern 7: ZeroGPU Decorator

**For functions that need GPU on HuggingFace Spaces:**
```python
from mosaic.hardware import spaces

@spaces.GPU(duration=120)  # Allocate GPU for 120 seconds
def gpu_intensive_operation(data):
    # This runs on GPU when available
    return process_on_gpu(data)
```

**The decorator is a no-op when not on HuggingFace Spaces.**

---

## Environment Setup

### Prerequisites

- **Python**: 3.10 or 3.11 (3.12 not yet supported)
- **uv**: Package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **GPU**: NVIDIA CUDA-capable GPU (optional but recommended)
- **HuggingFace token** with access to the PDM-Group model repository (no GitHub credentials are needed; all git dependencies are public)

### Setup Steps

#### 1. Clone Repository
```bash
git clone https://github.com/pathology-data-mining/mosaic.git
cd mosaic
```

#### 2. Install Dependencies
```bash
# Development installation (recommended)
make install-dev

# Or production only
make install

# Activate virtual environment
source .venv/bin/activate
```

#### 3. Set Environment Variables
```bash
# Required for model access
export HF_TOKEN="your_huggingface_token_here"

# Optional: Set cache directory
export HF_HOME="/path/to/huggingface/cache"

# Optional: Set data directory
export MOSAIC_DATA_DIR="/path/to/mosaic/data"

# Optional: Set Gradio server port
export GRADIO_SERVER_PORT="7860"
```

**Add to `~/.bashrc` or `~/.zshrc` for persistence.**

#### 4. Verify Installation
```bash
# Check version
python -c "import mosaic; print('Mosaic installed successfully')"

# Run tests
make test-fast

# Download models (requires HF_TOKEN)
make download-models
```

### Docker Setup

**Build Docker image:**
```bash
# No credentials needed (all dependencies are public)
make docker-build

# Or manually
./build.sh
```

**Run Docker container:**
```bash
# Web UI (image CMD is `mosaic`; MOSAIC_SUPERVISE=1 runs it under the supervisor)
make docker-run

# Single slide (the command must start with `mosaic`; the image has no ENTRYPOINT)
docker run --gpus=all -e HF_TOKEN -v $(PWD)/data:/mnt/data -v $(PWD)/output:/mnt/output \
  mskmind/mosaic mosaic --slide-path /mnt/data/slide.svs --output-dir /mnt/output

# Or use the wrapper, which handles mounts, GPU and the HF cache
./mosaic-docker --slide-path /path/to/slide.svs --output-dir /path/to/output
```

### HuggingFace Spaces Deployment

The production Space (`raylim/mosaic`) is a **Docker SDK** Space built from the
`Dockerfile` (README front matter `sdk: docker`, CMD `["mosaic"]`). A
staging Space (`raylim/mosaic-staging`) is used to verify a deploy first.
`app.py` + `requirements.txt` are only for a Gradio-SDK/ZeroGPU Space and are not
used by the Docker Space.

**Requirements:**
1. Added to PDM Group on HuggingFace
2. `HF_TOKEN` secret (read access to the model repository) in the Space settings

**Deployment:**
```bash
scripts/deploy_hf_space.sh hf-staging   # verify on staging first
scripts/deploy_hf_space.sh hf           # production
```
The GitHub history contains a large blob the Space repo rejects, so the script
pushes a commit with the same tree on top of the Space's own history; its
`Source-Commit:` trailer records the GitHub commit. After the rebuild,
`GET /healthz` reports health, GPU queue, memory and `mosaic_commit`, which should
match the deployed commit.

**Monitoring:** `scripts/hf_space_e2e.py` (`make e2e-hf-space`) drives the live
Space with Playwright through a full analysis of a public TCGA slide; `scripts/hf_space_e2e_agent.sh`
with `scripts/hf_space_e2e_agent_prompt.md` runs it on a schedule through Claude
Code and files/updates a Jira issue on failure. `scripts/hf_space_probe.py` runs from cron every ~10 minutes: it checks the Space stage, `/healthz` and the age of the latest e2e report, and emails only on a state change (alert after 3 failed runs in a row, recovery, new deploy).

---

## Git Workflow

### Branch Strategy

- **`main`** - Production-ready code
- **`dev`** - Development branch
- **`feature/name`** - Feature branches
- **`fix/name`** - Bug fix branches

### Commit Message Convention

**Format:**
```
<type>: <short description>

<optional detailed explanation>

<optional footer>
```

**Types:**
- `feat:` - New feature
- `fix:` - Bug fix
- `refactor:` - Code restructuring (no functional changes)
- `test:` - Add or update tests
- `docs:` - Documentation changes
- `style:` - Code formatting (black, etc.)
- `perf:` - Performance improvements
- `chore:` - Maintenance tasks

**Examples:**
```
feat: add batch processing optimization for multi-slide analysis

Implemented ModelCache class to load models once and reuse across
slides in a batch. This provides 1.25x-1.45x speedup for batches.

Closes #42

---

fix: resolve T4 GPU out-of-memory errors in Paladin inference

Added aggressive memory management for T4 GPUs that deletes Paladin
models immediately after inference instead of caching.

---

test: add regression tests for single slide analysis

Ensures backward compatibility with original analyze_slide() function.
```

### Pull Request Process

1. **Create feature branch**
   ```bash
   git checkout -b feature/your-feature
   ```

2. **Make changes, format, then commit**

   Always run `make format` and `make quality` **before** committing. The CI
   `code-quality` workflow blocks the PR if black formatting is not applied.
   ```bash
   make format          # auto-format (must run before every commit)
   make quality         # format-check + lint (mirrors CI)
   git add .
   git commit -m "feat: add your feature"
   ```

3. **Run tests**
   ```bash
   make test-coverage
   ```

4. **Push to remote**
   ```bash
   git push origin feature/your-feature
   ```

5. **Create Pull Request**
   - Go to GitHub repository
   - Click "New Pull Request"
   - Select your branch
   - Fill in PR template:
     - **Description**: What does this PR do?
     - **Testing**: How was it tested?
     - **Related Issues**: Closes #123

6. **Wait for CI checks**
   - Tests must pass (Python 3.10, 3.11)
   - Code quality checks must pass
   - Docker build must succeed

7. **Address review feedback**
   ```bash
   # Make changes
   git add .
   git commit -m "fix: address review feedback"
   git push origin feature/your-feature
   ```

8. **Merge** (after approval)
   - Squash and merge (recommended for feature branches)
   - Regular merge (for larger changes)

---

## Critical Files Reference

### Configuration Files

| File | Purpose | Key Contents |
|------|---------|--------------|
| `pyproject.toml` | Project configuration | Dependencies, scripts, pytest config, pylint settings |
| `uv.lock` | Dependency lock file | Exact versions of all packages |
| `Makefile` | Development commands | Targets for testing, building, running (`make help`) |
| `Dockerfile` | Container definition | Digest-pinned `python:3.10-slim`, uv 0.9.7, `uv sync --frozen --no-dev`, `MOSAIC_SUPERVISE=1`, CMD `["mosaic"]` |
| `.github/workflows/*.yml` | CI/CD pipelines | Tests, code quality, Docker builds |
| `src/mosaic/model_versions.py` | Model weight pins | HF repo revisions used by every download |
| `requirements.txt` | Gradio-SDK Space deps (`app.py` only) | Same Paladin/Mussel pins as `pyproject.toml` |

### Documentation Files

| File | Purpose | Audience |
|------|---------|----------|
| `README.md` | User documentation | End users |
| `ARCHITECTURE.md` | Code organization | Developers |
| `CONTRIBUTING.md` | Contribution guide | Contributors |
| `README-docker.md` | Running the Docker image | End users |
| `MAKEFILE_USAGE.md`, `MAKEFILE_QUICK_REF.md` | Makefile targets | Developers |
| `CLAUDE.md` (this file) | AI assistant guide | AI assistants |

### Data Files

| File | Purpose |
|------|---------|
| `data/paladin_model_map.csv` | Cancer subtype → biomarker panel + subtype-specific Paladin models |
| `data/paladin_ats_model_map.csv` | (subtype, target) → Paladin-ATS models (from `scripts/build_paladin_ats_map.py`) |
| `data/sex_original_to_idx.csv` | Sex encoding (Male=0, Female=1) |
| `data/tissue_site_original_to_idx.csv` | Tissue site location encoding |
| `data/metadata/target_dict.tsv` | Model output class mappings |
| `data/metadata/int_to_name_class_mapping.tsv` | Cancer type name mappings |

### Entry Points

| File | CLI Command | Purpose |
|------|-------------|---------|
| `src/mosaic/launcher.py:main` | `mosaic` | Console script; supervises the UI when `MOSAIC_SUPERVISE=1` |
| `src/mosaic/gradio_app.py:main` | `python -m mosaic.gradio_app` | CLI/UI implementation (no supervisor) |
| `src/mosaic/inference/aeon.py:main` | `aeon_inference` | Standalone Aeon inference |
| `src/mosaic/inference/paladin.py:main` | `paladin_inference` | Standalone Paladin inference |
| `app.py` | (Gradio-SDK Space) | ZeroGPU/Gradio-SDK entry point; not used by the Docker Space |
| `mosaic-docker` | `./mosaic-docker` | Runs the CLI in the Docker image |

---

## Quick Reference Card

### Most Common Commands

```bash
# Setup
make install-dev
export HF_TOKEN="your_token"

# Development
make format           # Before committing
make test-fast        # Quick validation
make test-coverage    # Before PR

# Running
make run-ui                                  # Web interface
make run-single SLIDE=x.svs OUTPUT=out/      # CLI single
make run-batch CSV=settings.csv OUTPUT=out/  # CLI batch

# Docker
make docker-build     # Build image
make docker-run       # Run container
make docker-shell     # Debug container

# Quality
make format-check     # CI formatting check
make lint             # Code quality
make quality          # All checks
```

### File Location Quick Lookup

| What | Where |
|------|-------|
| `mosaic` command | `src/mosaic/launcher.py` |
| CLI routing / runners | `src/mosaic/gradio_app.py`, `src/mosaic/cli/` |
| Core analysis | `src/mosaic/analysis.py` |
| Web UI | `src/mosaic/ui/app.py`, `src/mosaic/ui/pipeline.py` |
| Health / GPU queue / cancel | `src/mosaic/health.py`, `gpu_queue.py`, `run_control.py` |
| Provenance / model pins | `src/mosaic/build_info.py`, `model_versions.py` |
| GPU detection | `src/mosaic/hardware.py` |
| Model caching | `src/mosaic/model_manager.py` |
| Cancer subtype inference | `src/mosaic/inference/aeon.py` |
| Biomarker inference | `src/mosaic/inference/paladin.py` |
| Test mocks | `tests/conftest.py` |
| Main tests | `tests/test_*.py`, `integration/`, `tests/e2e/` |

### Common Error Solutions

| Error | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'paladin'` | Run `uv sync` (Paladin is a public git dependency) |
| `HuggingFace authentication failed` | Set `HF_TOKEN` environment variable |
| `CUDA out of memory` | Run fewer analyses at once; T4 settings (one GPU slot, no Paladin caching) are applied automatically |
| `Port 7860 already in use` | Set `GRADIO_SERVER_PORT=7861` |
| `Tests fail with import errors` | Run `make install-dev` to install test dependencies |
| `Docker build fails at uv sync --frozen` | `uv.lock` is out of date: run `uv lock` and commit it (CI checks `uv lock --check`) |

---

## Change Log

| Date | Changes |
|------|---------|
| 2026-01-21 | Initial CLAUDE.md creation |
| 2026-12-03 | Synced with code: Gradio 5.x pin; public pinned Paladin/Mussel (no SSH/GH_TOKEN); `mosaic.launcher` + supervisor; new modules (health, gpu_queue, run_control, maintenance, slide_validation, build_info, model_versions, settings, tcga, user storage/results, cli/, ui/pipeline); reproducibility (pinned models, seeded subsampling, provenance, golden tests); CI (`uv lock --check`, integration tests, Docker smoke tests, no SSH secret); Docker SDK Space deploy via `scripts/deploy_hf_space.sh` |

---

**End of AI Assistant Guide**

For questions or updates to this guide, please submit a pull request or create an issue.
