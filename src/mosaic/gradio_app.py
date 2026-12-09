"""Mosaic command-line interface entry point.

Routes command-line invocations to the appropriate mode:
- Single slide processing  (--slide-path)
- Batch processing         (--slide-csv)
- Web interface            (default, no slide arguments)

Heavy logic lives in dedicated sub-modules:
  mosaic.model_download   — HuggingFace model/metadata downloading
  mosaic.cli.args         — argument parser construction
  mosaic.cli.validation   — input checks, run before any model is downloaded
  mosaic.cli.runners      — single-slide and batch execution

Those (and the UI) import torch and Gradio, which takes ~20 s, so they are
loaded on first use (module ``__getattr__``): ``mosaic --help`` and input
errors answer immediately.
"""

import importlib
import sys
from argparse import ArgumentParser  # noqa: F401  (tests patch parse_args here)
from pathlib import Path

import pandas as pd
from loguru import logger

from mosaic import __version__
from mosaic.build_info import log_runtime_build_info
from mosaic.cli import validation
from mosaic.cli.args import build_parser
from mosaic.cli.validation import CliInputError

_LAZY = {
    "download_and_process_models": "mosaic.model_download",
    "download_metadata": "mosaic.model_download",
    "download_models": "mosaic.model_download",
    "get_data_directory": "mosaic.data_directory",
    "launch_gradio": "mosaic.ui",
    "set_cancer_subtype_maps": "mosaic.ui.pipeline",
    "get_oncotree_code_name": "mosaic.ui.utils",
    "prepare_batch": "mosaic.cli.runners",
    "prepare_single": "mosaic.cli.runners",
    "run_batch": "mosaic.cli.runners",
    "run_single_slide": "mosaic.cli.runners",
}


def __getattr__(name):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _lazy(name):
    """The module attribute ``name``: a test's patch if set, else imported."""
    return getattr(sys.modules[__name__], name)


def _input_error(parser: ArgumentParser, message: str) -> None:
    """Report bad input like argparse does (exit code 2), without the usage
    block, which says nothing about a missing file or a misspelt value."""
    parser.exit(2, f"{parser.prog}: error: {message}\n")


def _quick_checks(parser: ArgumentParser, args) -> None:
    """Checks that need no models, data or slide reader."""
    problem = validation.output_dir_problem(args.output_dir)
    if problem:
        parser.error(problem)
    if args.slide_path:
        problem = validation.slide_problem(args.slide_path, read=False)
        if problem:
            _input_error(parser, problem)
    else:
        # The CSV's structure only: its rows' paths and values are checked
        # together (once the subtype list is loaded), so every bad row is
        # reported in one message.
        try:
            validation.read_settings_csv(args.slide_csv)
        except CliInputError as e:
            _input_error(parser, str(e))


class ModelsNotCachedError(RuntimeError):
    """--skip-model-download, but the model data isn't in the local cache."""


# What --skip-model-download needs locally: the maps and the core models
# (Paladin models are fetched per subtype from the same pinned snapshot).
_REQUIRED_MODEL_FILES = (
    "paladin_model_map.csv",
    "ctranspath.pth",
    "aeon_model.pkl",
    "marker_classifier.pkl",
)


def _has_models(directory: Path) -> bool:
    return all((directory / name).exists() for name in _REQUIRED_MODEL_FILES)


def _cached_model_data() -> Path:
    """The model data directory, without touching the network.

    The configured (MOSAIC_DATA_DIR) or local ``data/`` directory if it holds
    the models (not just the maps: the Docker image ships only the CSVs in
    /app/data); otherwise the pinned model snapshot in the Hugging Face
    cache, which then becomes the data directory. It used to be ``data/``
    relative to the current directory, so --skip-model-download failed
    anywhere but the repository root.
    """
    data_dir = Path(_lazy("get_data_directory")())
    if _has_models(data_dir):
        return data_dir
    from huggingface_hub import snapshot_download

    from mosaic.data_directory import set_data_directory
    from mosaic.model_versions import MODEL_REPO, MODEL_REPO_REVISION

    try:
        cache_dir = Path(
            snapshot_download(
                repo_id=MODEL_REPO,
                revision=MODEL_REPO_REVISION,
                local_files_only=True,
            )
        )
    except Exception as e:  # pylint: disable=broad-except
        raise ModelsNotCachedError(
            "--skip-model-download: the models are not in the local cache "
            f"({type(e).__name__}). Run 'mosaic --download-models-only' once, "
            "or drop --skip-model-download."
        ) from e
    # The web UI's metadata download leaves a snapshot with only the CSVs.
    missing = [n for n in _REQUIRED_MODEL_FILES if not (cache_dir / n).exists()]
    if missing:
        raise ModelsNotCachedError(
            f"--skip-model-download: the cached models are incomplete (missing "
            f"{', '.join(missing)}). Run 'mosaic --download-models-only' once, "
            "or drop --skip-model-download."
        )
    set_data_directory(cache_dir)
    return cache_dir


def _local_subtype_maps():
    """Subtype maps from the cached model data (--skip-model-download)."""
    logger.info("Skipping model download, using cached models...")
    cache_dir = _cached_model_data()
    model_map = pd.read_csv(Path(cache_dir) / "paladin_model_map.csv")
    cancer_subtypes = model_map["cancer_subtype"].unique().tolist()
    get_name = _lazy("get_oncotree_code_name")
    cancer_subtype_name_map = {"Unknown": "UNK"}
    cancer_subtype_name_map.update(
        {f"{get_name(code)} ({code})": code for code in cancer_subtypes}
    )
    reversed_cancer_subtype_name_map = {
        value: key for key, value in cancer_subtype_name_map.items()
    }
    _lazy("set_cancer_subtype_maps")(
        cancer_subtype_name_map, reversed_cancer_subtype_name_map, cancer_subtypes
    )
    return cancer_subtype_name_map, reversed_cancer_subtype_name_map, cancer_subtypes


def _main():
    """Entry point: parse arguments and dispatch to the correct mode."""
    parser = build_parser()
    args = parser.parse_args()
    cli_mode = bool(args.slide_path or args.slide_csv)
    global _CLI_RUN  # pylint: disable=global-statement
    _CLI_RUN = cli_mode
    if cli_mode:
        _quick_checks(parser, args)

    log_runtime_build_info(__version__)
    if args.debug:
        logger.add("debug.log", level="DEBUG")
        logger.debug("Debug logging enabled")

    # Handle model download options
    if getattr(args, "download_models_only", False):
        logger.info("Downloading models from HuggingFace...")
        _lazy("download_and_process_models")()
        logger.info("✓ Model download complete. Exiting.")
        return

    skip_download = getattr(args, "skip_model_download", False)
    if skip_download:
        try:
            maps = _local_subtype_maps()
        except ModelsNotCachedError as e:
            _input_error(parser, str(e))
    else:
        # Metadata only (fast). The UI downloads models in the background; the
        # CLI downloads them after its inputs pass every check.
        maps = _lazy("download_metadata")()

    if not cli_mode:
        _lazy("launch_gradio")(
            server_name=args.server_name,
            server_port=args.server_port,
            share=args.share,
        )
        return

    single = bool(args.slide_path)
    try:
        settings = _lazy("prepare_single" if single else "prepare_batch")(args, *maps)
    except CliInputError as e:
        _input_error(parser, str(e))

    if not skip_download:
        _lazy("download_models")()

    if single:
        if not _lazy("run_single_slide")(args, *maps, settings=settings):
            sys.exit(1)
    elif not _lazy("run_batch")(args, *maps, settings=settings):
        sys.exit(1)


# Set by _main once argparse has read the command line (it accepts
# abbreviations such as --slide-p, so scanning argv would miss them).
_CLI_RUN = False


def main():
    """Entry point: parse arguments and dispatch to the correct mode."""
    try:
        _main()
    except KeyboardInterrupt:
        if not _CLI_RUN:
            raise
        # Ctrl-C ends a CLI run with the usual exit code, not a traceback.
        sys.stderr.write("mosaic: interrupted\n")
        sys.exit(130)


if __name__ == "__main__":
    main()
