"""Model downloading and initialization for Mosaic.

Downloads models and metadata from HuggingFace Hub and initialises the
global cancer-subtype mappings used by both the CLI and UI.
"""

import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from loguru import logger

from mosaic.data_directory import set_data_directory
from mosaic.model_versions import (
    MODEL_REPO,
    MODEL_REPO_REVISION,
    OPTIMUS_FILES,
    OPTIMUS_REPO,
    OPTIMUS_REVISION,
)
from mosaic.ui.pipeline import set_cancer_subtype_maps
from mosaic.ui.utils import get_oncotree_code_name


def download_metadata():
    """Load metadata files from local data/ directory or download from HuggingFace.

    Fast loading of small files needed for UI initialization.
    Prioritizes local files in data/ directory (bundled with Docker image).

    Returns:
        tuple: (cancer_subtype_name_map, reversed_cancer_subtype_name_map, cancer_subtypes)
    """
    # Check if metadata exists in local data/ directory (Docker deployment)
    local_data_dir = Path(__file__).parent.parent.parent / "data"
    local_model_map = local_data_dir / "paladin_model_map.csv"

    if local_model_map.exists():
        logger.info(f"Using local metadata from: {local_data_dir}")
        cache_dir = local_data_dir
    else:
        # Fall back to downloading from HuggingFace Hub
        logger.info("Downloading metadata from HuggingFace Hub...")
        cache_dir = Path(
            snapshot_download(
                repo_id=MODEL_REPO,
                revision=MODEL_REPO_REVISION,
                allow_patterns=[
                    "*.csv",  # Model maps and metadata
                    "tissue_site_*",  # Tissue site mappings
                    "metadata/*",  # Metadata files (including target_dict.tsv)
                ],
            )
        )
        logger.info(f"Metadata downloaded to: {cache_dir}")

    # Set the data directory for other modules to use
    set_data_directory(str(cache_dir))

    model_map = pd.read_csv(Path(cache_dir) / "paladin_model_map.csv")
    cancer_subtypes = model_map["cancer_subtype"].unique().tolist()
    cancer_subtype_name_map = {"Unknown": "UNK"}
    cancer_subtype_name_map.update(
        {f"{get_oncotree_code_name(code)} ({code})": code for code in cancer_subtypes}
    )
    reversed_cancer_subtype_name_map = {
        value: key for key, value in cancer_subtype_name_map.items()
    }

    # Set the global maps in the UI module
    set_cancer_subtype_maps(
        cancer_subtype_name_map, reversed_cancer_subtype_name_map, cancer_subtypes
    )

    return cancer_subtype_name_map, reversed_cancer_subtype_name_map, cancer_subtypes


def download_core_models():
    """Download core models: CTransPath, Optimus, Aeon, marker classifier.

    Priority models needed for basic analysis pipeline.
    Also downloads metadata files to ensure everything is in the same cache directory.
    """
    logger.info("Downloading core models (CTransPath, Optimus, Aeon)...")

    # Download CTransPath, Aeon, marker classifier, and metadata files
    # Include metadata to ensure all files are in same HF cache directory
    cache_dir = snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REPO_REVISION,
        allow_patterns=[
            "ctranspath.pth",
            "aeon_model.pkl",
            "marker_classifier.pkl",
            "*.csv",  # Model maps and metadata
            "tissue_site_*",  # Tissue site mappings
            "metadata/*",  # Metadata files (including target_dict.tsv)
        ],
    )
    # Update data directory to ensure models are found
    set_data_directory(str(cache_dir))
    logger.info(f"Core models downloaded to: {cache_dir}")

    # Download Optimus weights into the HF cache, where timm's
    # "hf-hub:repo@revision" loader finds them. Only the files: building the
    # model here (as before) held ~9 GB of host RAM just to warm the cache.
    if _optimus_cached():
        logger.info("Optimus model already cached")
    else:
        logger.info("Downloading Optimus model (~4.5GB)...")
    for filename in OPTIMUS_FILES:
        hf_hub_download(
            repo_id=OPTIMUS_REPO, filename=filename, revision=OPTIMUS_REVISION
        )
    logger.info("✓ Core models downloaded successfully")


def download_paladin_models(include_all: bool = False):
    """Download Paladin models.

    Lower priority models downloaded after core models.
    Excludes optimus.pkl since we download Optimus from bioptimus/H-optimus-0 instead.

    Args:
        include_all: Also download the paladin_redo/ and Paladin-ATS
            (paladin_ats/) models (~30 GB more). Used by the CLI so a full
            download leaves a complete cache for --skip-model-download and
            offline runs. The web app leaves them to on-demand download.
    """
    logger.info("📦 Downloading Paladin models...")
    allow_patterns = ["paladin/*.pkl"]
    if include_all:
        allow_patterns += ["paladin_redo/*.pkl", "paladin_ats/*.pkl"]
    cache_dir = snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REPO_REVISION,
        allow_patterns=allow_patterns,
    )
    # Update data directory to ensure models are found
    set_data_directory(str(cache_dir))
    logger.info(f"✅ Paladin models downloaded successfully to: {cache_dir}")


def _optimus_cached() -> bool:
    """True if every Optimus file is already in the HuggingFace cache."""
    try:
        from huggingface_hub import try_to_load_from_cache

        return all(
            isinstance(
                try_to_load_from_cache(
                    OPTIMUS_REPO, filename, revision=OPTIMUS_REVISION
                ),
                str,
            )
            for filename in OPTIMUS_FILES
        )
    except Exception:  # pylint: disable=broad-except
        return False


def download_models():
    """Download the core and all Paladin models (not the metadata)."""
    download_core_models()
    download_paladin_models(include_all=True)


def download_and_process_models():
    """Download all models and initialize cancer subtype mappings.

    Downloads metadata, core models, and Paladin models synchronously.

    Returns:
        tuple: (cancer_subtype_name_map, reversed_cancer_subtype_name_map, cancer_subtypes)
    """
    result = download_metadata()
    download_models()
    return result
