
# Mosaic Architecture

This document describes the internal architecture and module organization of the Mosaic application.

## Overview

Mosaic is a deep learning pipeline for analyzing H&E whole slide images (WSIs) to predict:
1. **Cancer Subtypes** using the Aeon model
2. **Biomarkers** using the Paladin model

The application is organized into several focused modules with clear separation of concerns.

## Module Structure

The Mosaic application has been refactored for better readability and maintainability. The codebase is now organized into the following modules:

### Core Modules

#### `mosaic.launcher` (Console Entry Point)
- **Location**: `src/mosaic/launcher.py`
- **Purpose**: The `mosaic` console script (`mosaic = "mosaic.launcher:main"` in `pyproject.toml`)
- **Responsibilities**:
  - If `MOSAIC_SUPERVISE=1` (set in the Dockerfile) and the arguments are a web-UI launch, run `mosaic.supervisor.supervise()`
  - Otherwise call `mosaic.gradio_app.main()` (CLI runs are never supervised)
  - Kept import-light so the long-lived supervisor process does not load torch or create a CUDA context

#### `mosaic.supervisor`
- **Location**: `src/mosaic/supervisor.py`
- **Purpose**: Keep the web UI running
- **Responsibilities**:
  - Run the UI as a child process (`python -m mosaic.gradio_app`)
  - Restart it after an abnormal exit, with backoff; give up after more than 5 restarts in 30 minutes; a clean exit or a usage error (exit code 2) is not restarted
  - Forward SIGTERM/SIGINT to the child; reap orphaned processes when running as PID 1 in a container
- `python -m mosaic.gradio_app` (Makefile `run-*` targets) and `app.py` bypass the supervisor.

#### `mosaic.gradio_app`
- **Location**: `src/mosaic/gradio_app.py`
- **Purpose**: Route a run to single-slide, batch or web-UI mode
- **Responsibilities**:
  - Model/metadata download (`mosaic.model_download`; UI mode downloads metadata first and models in the background)
  - Dispatch to `mosaic.cli.runners.run_single_slide()` / `run_batch()` or `mosaic.ui.launch_gradio()`

#### `mosaic.cli` Package
- **`cli.args`**: argument parser (including `--paladin-weights {ats,subtype}`)
- **`cli.runners`**: single-slide and batch execution; batch runs load models once (`model_manager.load_all_models`); every run writes `run_metadata.json` (provenance and inputs) to the output directory

#### `mosaic.analysis`
- **Location**: `src/mosaic/analysis.py`
- **Purpose**: Core slide analysis logic
- **Responsibilities**:
  - Tissue segmentation
  - Feature extraction (CTransPath and Optimus)
  - Feature filtering with marker classifier
  - Aeon inference (cancer subtype prediction)
  - Paladin inference (biomarker prediction)
- **Key Functions**: `analyze_slide()` (optional `model_cache` for pre-loaded models), `extract_slide_features()`, `run_inference_from_features()` (multi-slide samples)

#### Model and Settings Modules
- **`model_manager`**: `ModelCache` and `load_all_models()` / `load_paladin_model_for_inference()`; on T4 Paladin models are loaded and freed per inference, on other GPUs they are cached
- **`model_download`**: downloads models and metadata from Hugging Face and builds the cancer-subtype maps
- **`model_versions`**: pinned revisions of the model repositories (`PDM-Group/paladin-aeon-models`, `bioptimus/H-optimus-0`); every download uses them
- **`data_directory`**: locates model data (`MOSAIC_DATA_DIR`, Hugging Face cache or local `data/`) and the TCGA slide cache
- **`settings`**: slide settings constants, CSV loading and normalization, with no Gradio import; Paladin weights `ats` (pan-cancer, default) or `subtype`
- **`hardware`**: GPU detection (`IS_T4_GPU`, `IS_ZEROGPU`, `IS_HF_SPACES`, `GPU_TYPE`) and defaults (`DEFAULT_BATCH_SIZE`, `DEFAULT_NUM_WORKERS`, `DEFAULT_CONCURRENCY_LIMIT`); `spaces` decorator (no-op outside ZeroGPU)
- **`build_info`**: provenance (Mosaic version and commit, image tag/digest, Mussel/Paladin/torch versions, model revisions, tile cap and seed, Paladin weights) recorded with every result

#### Web-Service Modules
- **`health`**: `/healthz` report (status, GPU queue, memory); marks the process unhealthy after a fatal CUDA error (`cuda_usable()` probe) or a wedged analysis (no progress for `MOSAIC_WEDGED_MINUTES`, default 60) and, under the supervisor, exits so it is restarted; `release_memory()` returns freed heap memory to the OS
- **`gpu_queue`**: FIFO admission to the GPU (`DEFAULT_CONCURRENCY_LIMIT` slots, i.e. one on a T4); waiters see their queue position and an estimated wait; one GPU run per user; at most `MOSAIC_MAX_GPU_WAITING` (10) waiting. Cached TCGA results do not take a slot
- **`run_control`**: stops a run on Cancel, a closed tab or a time limit (`MOSAIC_MAX_RUN_MINUTES`, `MOSAIC_MAX_SAMPLE_MINUTES`; `MOSAIC_MAX_SLIDES_PER_RUN`; defaults apply on HF Spaces only), checked at each pipeline stage and on each tqdm step via a hook on Gradio's `Progress`
- **`maintenance`**: deletes per-session result folders and temporary slide folders older than `MOSAIC_SESSION_TTL_HOURS` (default 12)
- **`slide_validation`**: rejects uploads that Mussel's WSI backend cannot open and decode
- **`tcga`**: fetches TCGA slides and clinical metadata from GDC by UUID or barcode; caches slides and analysis results
- **`user_storage`** / **`user_results`**: per-user ephemeral slide storage (with quota) and saved results on HF Spaces
- **`telemetry`**: usage, cost and failure events for the web UI (not the CLI)

#### `mosaic.ui` Package
- **Location**: `src/mosaic/ui/`
- **Purpose**: Gradio web interface components
- **Submodules**:
  
  - **`ui.__init__.py`**: Exports the main `launch_gradio` function
  
  - **`ui.app`**: Gradio interface definition
    - UI layout and component definitions
    - Event handlers for user interactions
    - Mounts `/healthz` (and the OAuth routes on HF Spaces); runs the wedged-analysis watchdog
    - Key Function: `launch_gradio()`; re-exports `analyze_slides()` and `set_cancer_subtype_maps()` from `ui.pipeline`

  - **`ui.pipeline`**: analysis pipeline for the UI
    - `analyze_slides()` generator: GPU queue, cancel/time limits, single vs batch (models loaded once for multiple slides), multi-slide samples
    - Global model/cancer-subtype state: `set_cancer_subtype_maps()`, background model download

  - **`ui.user_tabs`**: My Files and My Results tabs

  - **`ui.oauth`**: Hugging Face OAuth (authorization code flow) for the Docker SDK Space
  
  - **`ui.utils`**: UI utility functions
    - Settings validation (Gradio warnings around `settings.normalize_settings()`)
    - CSV file handling
    - OncoTree API integration
    - User session directory management
    - Key Functions: `validate_settings()`, `load_settings()` (from `settings`), `get_oncotree_code_name()`, `create_user_directory()`

### Inference Modules

#### `mosaic.inference`
- **Location**: `src/mosaic/inference/`
- **Purpose**: ML model inference implementations
- **Submodules**:
  - `aeon.py`: Cancer subtype inference (`run()`, `run_with_model()`)
  - `paladin.py`: Biomarker inference (`run()`, `run_with_models()`); Paladin-ATS or subtype-specific weights, reported in a `Weights` column
  - `data.py`: Data structures and utilities; slides with more than `DEFAULT_N_MAX_TILES` (20,000) tiles are subsampled with a fixed seed (`TILE_SUBSAMPLE_SEED`)
- Aeon/Paladin DataLoaders use `num_workers=0` (features are already in memory); tile feature extraction uses the hardware-specific worker count

## Code Organization Benefits

1. **Separation of Concerns**: UI, analysis, and CLI logic are now clearly separated
2. **Improved Maintainability**: Each module has a single, well-defined responsibility
3. **Better Testability**: Individual modules can be tested independently
4. **Enhanced Readability**: Reduced file sizes and clear module boundaries
5. **Reusability**: Analysis functions can be imported and used without UI dependencies

## Import Flow

```
launcher.main()                          # `mosaic` console script
├── supervisor.supervise()               # MOSAIC_SUPERVISE=1 and a UI launch
│   └── python -m mosaic.gradio_app      # child process, restarted on failure
└── gradio_app.main()
    ├── download_metadata() / download_and_process_models() [from model_download]
    │   └── set_cancer_subtype_maps() [from ui.pipeline]
    ├── run_single_slide() / run_batch() [from cli.runners]
    │   └── analyze_slide() [from analysis]
    │       ├── segment_tissue() [from mussel]
    │       ├── get_features() [from mussel]
    │       ├── filter_features() [from mussel]
    │       ├── run_aeon() [from inference]
    │       └── run_paladin() [from inference]
    └── launch_gradio() [from ui]
        ├── analyze_slides() [from ui.pipeline]
        │   ├── gpu_queue / run_control
        │   └── analyze_slide() [from analysis]
        └── validate_settings() [from ui.utils]
```

## File Size Comparison

Historical: line counts at the original refactor (the modules have since grown and been split further, see above).

File | Original | Refactored | Change
-----|----------|------------|--------
`gradio_app.py` | 843 lines | 230 lines | -73%
UI Components | - | 474 lines | +474
Analysis Logic | - | 200 lines | +200

The refactoring distributed the original monolithic file into focused, maintainable modules while maintaining all functionality.

## Key Dependencies

### External Libraries

- **Gradio** (5.x, pinned `>=5.49,<6`): Web interface framework for creating the UI
- **PyTorch**: Deep learning framework for model inference
- **Pandas**: Data manipulation and CSV handling
- **Mussel** (`mussel-pathology`, public git tag v1.6.0): Pathology-specific utilities for:
  - Reading whole-slide images (tiffslide backend by default)
  - Tissue segmentation
  - Feature extraction (CTransPath, Optimus)
  - Marker classification
- **Paladin** (public git repository, pinned commit): Biomarker prediction models
- **HuggingFace Hub**: Model downloading and management
- **Loguru**: Logging with enhanced features

### Model Components

1. **CTransPath**: Pre-trained vision transformer for histopathology feature extraction
2. **Optimus**: Foundation model for pathology image features
3. **Marker Classifier**: Filters features to tumor-relevant regions
4. **Aeon**: Multi-task model for cancer subtype classification
5. **Paladin**: Suite of models for biomarker prediction across cancer subtypes (pan-cancer Paladin-ATS weights by default, subtype-specific weights optional)

## Data Flow

```
WSI File (*.svs, *.tif)
    ↓
Tissue Segmentation (Mussel)
    ↓
CTransPath Feature Extraction
    ↓
Marker Classification (filter to tumor regions)
    ↓
Optimus Feature Extraction (on filtered tiles)
    ↓
├── Aeon Inference → Cancer Subtype Predictions
│       ↓
└── Paladin Inference → Biomarker Predictions
        ↓
    Results (CSV, Visualizations)
```

## Design Principles

1. **Modularity**: Each component has a single, well-defined responsibility
2. **Testability**: Modules can be tested independently with mocking
3. **Reusability**: Core analysis functions can be used without UI
4. **Maintainability**: Clear interfaces and documentation
5. **Extensibility**: New models or features can be added with minimal changes

## Future Enhancements

Potential areas for extension:

- Support for additional image formats
- Integration with PACS systems
- Support for additional biomarkers
- Cloud deployment configurations

