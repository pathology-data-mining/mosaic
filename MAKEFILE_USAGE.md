# Makefile Usage Guide

This document provides detailed information about the Makefile targets available in the Mosaic project.

## Quick Start

```bash
# See all available commands
make help

# Setup development environment
make install-dev

# Run tests
make test

# Launch web interface
make run-ui
```

## Development Setup

### `make install`
Install production dependencies only (no dev tools).
```bash
make install
```

### `make install-dev`
Install all dependencies including development tools (pytest, pylint, black, playwright, etc.).
```bash
make install-dev
```

### `make install-p40`
Build a separate `mosaic-p40` environment with PyTorch and torchvision compiled from source for Tesla P40 GPUs (`sm_61`, which current prebuilt wheels omit). Runs `scripts/setup_mosaic_p40_env.sh`; see the script's `--help` for the toolchain and CUDA environment variables.
```bash
make install-p40
```

## Testing

### `make test`
Run the unit tests (`tests/`, with coverage from the pytest defaults in `pyproject.toml`), then the integration tests (`integration/`).
```bash
make test
```

### `make test-fast`
Run the unit tests without coverage (faster execution).
```bash
make test-fast
```

### `make test-coverage`
Run the unit tests with detailed coverage report (terminal + HTML). CI runs this.
```bash
make test-coverage
# View HTML report at: htmlcov/index.html
```

### `make test-integration`
Run the integration tests in `integration/`: a real Gradio server with the models mocked (no GPU needed). CI runs this.
```bash
make test-integration
```

### `make test-e2e` / `make test-e2e-headed`
Run the end-to-end tests in `tests/e2e/` (`--e2e`; needs a GPU, the models and the test slide). `-headed` shows the browser window.
```bash
make test-e2e
```
The golden-value tests (`tests/e2e/test_golden.py`) are part of this suite; re-record them after an intended change with `pytest tests/e2e/test_golden.py --e2e --update-golden`.

### `make test-e2e-slurm` / `make test-e2e-slurm-firefox`
Submit the end-to-end tests to SLURM (`sbatch scripts/submit_e2e_test.sh`); logs go to `logs/`.
```bash
make test-e2e-slurm
```

### `make e2e-hf-space`
Run the end-to-end check of the deployed Hugging Face Space (`scripts/hf_space_e2e.py`; needs only Playwright). Output goes to `hf_e2e_out/`.
```bash
make e2e-hf-space
```

### `make test-ui`
Run only UI-related tests.
```bash
make test-ui
```

### `make test-cli`
Run only CLI-related tests.
```bash
make test-cli
```

### `make test-verbose`
Run tests with verbose output and show print statements.
```bash
make test-verbose
```

### `make test-specific`
Run a specific test file, class, or method.
```bash
# Run specific test file
make test-specific TEST=tests/test_cli.py

# Run specific test class
make test-specific TEST=tests/test_cli.py::TestArgumentParsing

# Run specific test method
make test-specific TEST=tests/test_cli.py::TestArgumentParsing::test_no_arguments_launches_web_interface
```

## Code Quality

### `make lint`
Check code for linting issues using pylint (src only for speed).
```bash
make lint
```

### `make lint-strict`
Run pylint on both src and tests (slower but comprehensive).
```bash
make lint-strict
```

### `make format`
Format code using black formatter.
```bash
make format
```

### `make format-check`
Check if code is properly formatted without making changes.
```bash
make format-check
```

### `make quality`
Run all code quality checks (format-check + lint).
```bash
make quality
```

## Running the Application

### `make run-ui`
Launch the Gradio web interface locally.
```bash
make run-ui
# Open browser to http://localhost:7860
```

### `make run-ui-public`
Launch Gradio web interface with public sharing enabled.
```bash
make run-ui-public
# Returns a public gradio.app URL for sharing
```

### `make run-single`
Process a single slide from the command line.
```bash
make run-single SLIDE=data/my_slide.svs OUTPUT=output/
```

### `make run-batch`
Process multiple slides from a CSV file.
```bash
make run-batch CSV=data/settings.csv OUTPUT=output/
```

## Docker

### `make docker-build`
Build Docker image for Mosaic by running `./build.sh $(DOCKER_IMAGE_NAME):$(DOCKER_TAG)` (default `mskmind/mosaic:latest`). No SSH key or GitHub token is needed (all dependencies are public).
```bash
make docker-build
```

### `make docker-build-no-cache`
Build Docker image without using cache (useful for clean builds). This target honours `DOCKER_IMAGE_NAME` and `DOCKER_TAG`.
```bash
make docker-build-no-cache

# Build with custom image name and tag
make docker-build-no-cache DOCKER_IMAGE_NAME=my-mosaic DOCKER_TAG=v1.0.0
```

### `make docker-run`
Run Docker container in web UI mode (requires `HF_TOKEN`). The image's default command runs the UI under the supervisor.
```bash
make docker-run
# Access at http://localhost:7860
```

### `make docker-run-cli`
Run the `mosaic` CLI in the container with arbitrary arguments.
```bash
make docker-run-cli ARGS="--help"
```

### `make docker-run-single`
Run Docker container to process a single slide. The slide's directory is mounted read-only.
```bash
make docker-run-single SLIDE=path/to/my_slide.svs
# Results will be in ./output directory
```

### `make docker-run-batch`
Run Docker container for batch processing. The CSV's directory is mounted read-only, so slide paths in the CSV must resolve inside it.
```bash
make docker-run-batch CSV=path/to/settings.csv
# Results will be in ./output directory
```

### `make docker-shell`
Open an interactive shell inside the Docker container.
```bash
make docker-shell
```

### `make docker-tag`
Tag `$(DOCKER_IMAGE_NAME):$(DOCKER_TAG)` as `$(DOCKER_REGISTRY)/$(DOCKER_IMAGE_NAME):$(DOCKER_TAG)` (defaults: `docker.io/mskmind/mosaic:latest`).
```bash
make docker-tag DOCKER_REGISTRY=ghcr.io
```

### `make docker-push`
Tag (as above) and push the image. CI normally does this (`.github/workflows/docker.yml`).
```bash
make docker-push DOCKER_REGISTRY=ghcr.io DOCKER_TAG=latest
```

### `make docker-clean`
Remove local Docker image.
```bash
make docker-clean
```

### `make docker-prune`
Clean up Docker build cache to free space.
```bash
make docker-prune
```

## Cleanup

### `make clean`
Remove Python cache files and build artifacts.
```bash
make clean
```

### `make clean-outputs`
Remove generated output files (masks, CSVs).
```bash
make clean-outputs
```

### `make clean-all`
Remove all artifacts, cache, and Docker images.
```bash
make clean-all
```

## Model Management

### `make download-models`
Explicitly download required models from HuggingFace.
```bash
make download-models
# Note: Models are automatically downloaded on first run
```

## Paladin Model Sync

Maintainer targets wrapping `scripts/sync_paladin_models.py` (usage: `PROJECT=<name>`):

- `make gen-pkl-configs PROJECT=...` - Generate Hydra pkl configs for SLURM export
- `make upload-paladin-models PROJECT=...` - Upload pkl files to the HF model repo
- `make update-model-map PROJECT=...` - Update `paladin_model_map.csv` and push to HF
- `make sync-paladin-models PROJECT=...` - Run the upload and update-map phases

After changing the HF model repository, update the pinned revision in `src/mosaic/model_versions.py` and re-run the golden-value tests.

## CI/CD

### `make ci-test`
Install dev dependencies, run the unit tests with coverage, and check formatting (no pylint).
```bash
make ci-test
```

### `make ci-test-strict`
Same as `ci-test` plus pylint.
```bash
make ci-test-strict
```

### `make ci-docker`
Build Docker image for CI pipeline.
```bash
make ci-docker
```

## Development Utilities

### `make shell`
Open Python shell with project in path.
```bash
make shell
```

### `make ipython`
Open IPython shell with project in path.
```bash
make ipython
```

### `make notebook`
Start Jupyter notebook server.
```bash
make notebook
```

### `make check-deps`
Check for outdated dependencies.
```bash
make check-deps
```

### `make update-deps`
Update all dependencies (use with caution).
```bash
make update-deps
```

### `make lock`
Update uv.lock file.
```bash
make lock
```

## Git Hooks

### `make pre-commit-install`
Install a git pre-commit hook that runs `make format-check test-fast` before each commit.
```bash
make pre-commit-install
```

### `make pre-commit-uninstall`
Remove pre-commit hooks.
```bash
make pre-commit-uninstall
```

## Information

### `make info`
Display project information and key commands.
```bash
make info
```

### `make version`
Show version information.
```bash
make version
```

### `make tree`
Show project directory structure (requires `tree` command).
```bash
make tree
```

## Performance

### `make profile`
Profile single slide analysis to identify performance bottlenecks.
```bash
make profile SLIDE=tests/testdata/948176.svs
# Creates profile.stats file with profiling data
```

### `make benchmark`
Run performance benchmarks on test slide.
```bash
make benchmark
# Times full analysis pipeline
```

## Common Workflows

### Setting up for development
```bash
# 1. Install dependencies
make install-dev

# 2. Run tests to ensure everything works
make test

# 3. Install pre-commit hooks
make pre-commit-install
```

### Before committing changes
```bash
# Run quality checks
make quality

# Run tests
make test

# Clean up
make clean
```

### Preparing a release
```bash
# Run full CI suite
make ci-test

# Build and test a tagged Docker image
make docker-build-no-cache DOCKER_TAG=v1.0.0
make docker-run DOCKER_TAG=v1.0.0

# Push to registry
make docker-push DOCKER_REGISTRY=your-registry DOCKER_TAG=v1.0.0
```
Pushing a `v*` git tag also makes CI build and push the image to GHCR.

### Processing slides
```bash
# Web UI (recommended for exploration)
make run-ui

# Single slide (CLI)
make run-single SLIDE=data/sample.svs OUTPUT=results/

# Batch processing (CLI)
make run-batch CSV=data/batch_settings.csv OUTPUT=results/

# Using Docker
make docker-build
make docker-run-batch CSV=path/to/batch_settings.csv
```

## Customization

You can customize the Docker variables (`DOCKER_IMAGE_NAME`, `DOCKER_TAG`, `DOCKER_REGISTRY`) on the command line or through environment variables:

```bash
make docker-build-no-cache DOCKER_IMAGE_NAME=my-custom-mosaic DOCKER_TAG=dev
make docker-push DOCKER_IMAGE_NAME=my-custom-mosaic DOCKER_TAG=dev DOCKER_REGISTRY=my-registry.com
```

## Troubleshooting

### Tests fail
```bash
# Run with verbose output
make test-verbose

# Run specific failing test
make test-specific TEST=tests/test_file.py::test_name
```

### Docker build fails
```bash
# Build without cache
make docker-build-no-cache

# Check Docker logs
docker logs <container-id>
```

### Permission errors
```bash
# Clean and rebuild
make clean-all
make install-dev
```

### Out of disk space
```bash
# Clean Docker cache
make docker-prune

# Clean project artifacts
make clean
```
