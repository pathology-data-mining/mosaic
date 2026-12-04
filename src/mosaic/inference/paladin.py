"""Paladin model inference module for biomarker prediction.

This module provides functionality to run the Paladin deep learning models
for predicting various biomarkers from H&E whole slide image features, based
on the predicted or known cancer subtype.
"""

import csv
import pickle  # nosec
import sys
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from typing import Any, List, Optional

import numpy
import pandas as pd
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from mosaic.inference.data import (
    DEFAULT_N_MAX_TILES,
    SiteType,
    TileFeatureTensorDataset,
)
from mosaic.data_directory import PALADIN_ATS_MODEL_MAP
from mosaic.settings import (
    DEFAULT_PALADIN_WEIGHTS,
    PALADIN_WEIGHTS,
    PALADIN_WEIGHTS_LABELS,
)

# Constants
BATCH_SIZE = 8
NUM_WORKERS = 16


class UsageError(Exception):
    """A UsageError is raised when there's a problem with the command-line arguments."""

    pass


def load_model_map(
    model_map_path: str, weights: str = DEFAULT_PALADIN_WEIGHTS
) -> dict[Any, Any]:
    """Load the table mapping cancer subtypes and targets to Paladin models.

    A dict is returned, mapping each cancer_subtype to a table mapping a
    target to the pathname for the model that predicts it.

    ``model_map_path`` (paladin_model_map.csv) defines each subtype's targets
    and their subtype-specific weights. With ``weights="ats"``, the Paladin-ATS
    map stored next to it (paladin_ats_model_map.csv) replaces the weights of
    every (subtype, target) it lists; targets it doesn't list keep their
    subtype-specific weights, and it never adds targets to a panel.

    Args:
        model_map_path: Path to the CSV file containing the model map
        weights: "ats" (default) or "subtype"

    Returns:
        Dictionary mapping cancer subtypes to their target-specific models
    """
    if weights not in PALADIN_WEIGHTS:
        raise ValueError(
            f"Unknown Paladin weights {weights!r}; expected one of {PALADIN_WEIGHTS}"
        )
    models = defaultdict(dict)
    with Path(model_map_path).open() as fp:
        rdr = csv.DictReader(fp)
        for row in rdr:
            cancer_subtype = row["cancer_subtype"]
            target = row["target_name"]
            model = row["model_path"]
            models[cancer_subtype][target] = model

    if weights == "ats":
        ats_map_path = Path(model_map_path).parent / PALADIN_ATS_MODEL_MAP
        if not ats_map_path.exists():
            logger.warning(
                f"No Paladin-ATS map at {ats_map_path}; using subtype-specific weights"
            )
            return models
        with ats_map_path.open() as fp:
            for row in csv.DictReader(fp):
                panel = models.get(row["cancer_subtype"])
                if panel is not None and row["target_name"] in panel:
                    panel[row["target_name"]] = row["model_path"]
    return models


RESULT_COLUMNS = ["Cancer Subtype", "Biomarker", "Prob. Present", "Weights"]


def weights_label(model_path) -> str:
    """Display label for the weights a model file belongs to.

    Labelled per model rather than per run: in ATS mode, targets without an
    ATS model fall back to subtype-specific weights.
    """
    is_ats = "paladin_ats" in Path(str(model_path)).parts
    return PALADIN_WEIGHTS_LABELS["ats" if is_ats else "subtype"]


def load_aeon_scores(df: pd.DataFrame) -> dict[str, float]:
    """Load Aeon output table with cancer subtypes and confidence values.

    Args:
        df: DataFrame with columns 'Cancer Subtype' and 'Confidence'

    Returns:
        Dictionary mapping cancer subtypes to their confidence scores
    """
    score = {}
    for _, row in df.iterrows():
        subtype = row["Cancer Subtype"]
        confidence = row["Confidence"]
        score[subtype] = confidence
    return score


def select_cancer_subtypes(aeon_scores: dict[str, float], k=1) -> list[str]:
    """Select the top k cancer subtypes based on Aeon confidence scores.

    Args:
        aeon_scores: Dictionary mapping cancer subtypes to confidence scores
        k: Number of top subtypes to select (default: 1)

    Returns:
        List of cancer subtype codes sorted by confidence (highest first)
    """
    sorted_cancer_subtypes = list(
        sorted([(v, k) for k, v in aeon_scores.items()], reverse=True)
    )
    return [cancer_subtype for score, cancer_subtype in sorted_cancer_subtypes[:k]]


def select_models(cancer_subtypes: list[str], model_map: dict[Any, Any]) -> list[Any]:
    """Select Paladin models for the given cancer subtypes.

    Args:
        cancer_subtypes: List of cancer subtype codes
        model_map: Dictionary mapping cancer subtypes to their models

    Returns:
        List of tuples (cancer_subtype, target, model_path)
    """
    models = []
    for cancer_subtype, target, model in model_map.items():
        if cancer_subtype in cancer_subtypes:
            models.append((cancer_subtype, target, model))
    return models


def run_model_with_preloaded(device, dataset, model, num_workers, batch_size) -> float:
    """Run inference using a pre-loaded Paladin model (for batch processing).

    This function is optimized for batch processing where models are loaded
    once and reused instead of being reloaded for each slide.

    Args:
        device: Torch device (CPU or CUDA)
        dataset: TileFeatureTensorDataset containing the features
        model: Pre-loaded Paladin model (torch.nn.Module)
        num_workers: Ignored (features are in memory; kept for compatibility)
        batch_size: Batch size for inference

    Returns:
        Point estimate (predicted value) from the model
    """
    # Model is already loaded and on device, just set to eval mode
    model.eval()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        # Features are already in memory: worker processes (forks of the
        # whole app) only add start-up time and memory. num_workers is kept
        # in the signature for compatibility but no longer used here.
        num_workers=0,
    )

    batch = next(iter(dataloader))
    with torch.no_grad():
        batch["tile_tensor"] = batch["tile_tensor"].to(device)
        outputs = model(batch)

        logits = outputs["logits"]
        # Apply softplus to ensure positive values for beta-binomial parameters
        logits = torch.nn.functional.softplus(logits) + 1.0  # enforce concavity
        point_estimates = logits_to_point_estimates(logits)

        # sample_id = batch['sample_id'][0]
        class_assignment = point_estimates[0].item()
    return class_assignment


def run_model(device, dataset, model_path: str, num_workers, batch_size) -> float:
    """Run inference for the given dataset and Paladin model.

    Args:
        device: Torch device (CPU or CUDA)
        dataset: TileFeatureTensorDataset containing the features
        model_path: Path to the pickled Paladin model
        num_workers: Ignored (features are in memory; kept for compatibility)
        batch_size: Batch size for inference

    Returns:
        Point estimate (predicted value) from the model
    """

    logger.debug(f"[loading model {model_path}]")
    with Path(model_path).open("rb") as f:
        model = pickle.load(f)  # nosec
    model.to(device)

    return run_model_with_preloaded(device, dataset, model, num_workers, batch_size)


def logits_to_point_estimates(logits):
    """Convert model logits to point estimates for beta-binomial distribution.

    The logits tensor contains alpha and beta parameters interleaved.
    This function computes the mean of the beta-binomial distribution: alpha/(alpha+beta).

    Args:
        logits: Tensor of shape (batch_size, 2*(n_tasks)) with alpha/beta parameters

    Returns:
        Tensor of shape (batch_size, n_tasks) with point estimates
    """
    # logits is a tensor of shape (batch_size, 2 * (n_clf_tasks + n_reg_tasks))
    # need to convert it to a tensor of shape (batch_size, n_clf_tasks + n_reg_tasks)
    return logits[:, ::2] / (logits[:, ::2] + logits[:, 1::2])


def run(
    features: np.ndarray,
    aeon_results: Optional[pd.DataFrame] = None,
    cancer_subtype_codes: List[str] = None,
    model_map_path: str = None,
    model_path: str = None,
    metastatic: bool = False,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    use_cpu: bool = False,
    paladin_weights: str = DEFAULT_PALADIN_WEIGHTS,
):
    """Run Paladin inference for biomarker prediction on a single slide.

    Uses either Aeon predictions or user-provided cancer subtype codes to select
    the appropriate Paladin models for biomarker prediction.

    Args:
        features: NumPy array of tile features extracted from the WSI
        aeon_results: DataFrame with Aeon predictions (Cancer Subtype, Confidence)
        cancer_subtype_codes: List of OncoTree codes if cancer subtype is known
        model_map_path: Path to CSV file mapping subtypes/targets to model paths
        model_path: Path to a single Paladin model (alternative to model_map_path)
        metastatic: Whether the slide is from a metastatic site
        batch_size: Batch size for inference
        paladin_weights: "ats" (default) or "subtype"; see load_model_map
        num_workers: Ignored (features are in memory; kept for compatibility)
        use_cpu: Force CPU usage instead of GPU

    Returns:
        DataFrame with columns: Cancer Subtype, Target, Score

    Note:
        Either aeon_results or cancer_subtype_codes must be provided, but not both.
        Either model_map_path or model_path must be provided, but not both.
    """

    if aeon_results is not None:
        aeon_scores = load_aeon_scores(aeon_results)
        target_cancer_subtypes = select_cancer_subtypes(aeon_scores)
    else:
        target_cancer_subtypes = cancer_subtype_codes

    # Build a dataset to feed to the model
    site = SiteType.METASTASIS if metastatic else SiteType.PRIMARY

    dataset = TileFeatureTensorDataset(
        tile_features=features,
        site_type=site,
        n_max_tiles=DEFAULT_N_MAX_TILES,
    )

    device = torch.device(
        "cuda" if not use_cpu and torch.cuda.is_available() else "cpu"
    )

    results = []
    if model_path:
        cancer_subtype, target = "None", "None"
        try:
            score = run_model(device, dataset, model_path, num_workers, batch_size)
            results.append((cancer_subtype, target, score, weights_label(model_path)))
            logger.info(
                f"cancer_subtype: {cancer_subtype}  target: {target}  score: {score}"
            )
        except Exception as exc:
            logger.error(
                f"Unable to run model for {cancer_subtype} target {target}\n{exc}"
            )
            # Keep a row with a missing probability so the failure is visible
            results.append(
                (cancer_subtype, target, float("nan"), weights_label(model_path))
            )

    elif model_map_path:
        model_map = load_model_map(model_map_path, weights=paladin_weights)
        for cancer_subtype in target_cancer_subtypes:
            if cancer_subtype not in model_map:
                logger.warning(f"Warning: no models found for {cancer_subtype}")
                continue

            if "MSI_TYPE" in model_map[cancer_subtype]:
                # Run MSI_TYPE model first, to determine if we should run other/MSS models
                logger.info(f"Running MSI_TYPE model for {cancer_subtype} first")
                try:
                    msi_score = run_model(
                        device,
                        dataset,
                        model_map[cancer_subtype]["MSI_TYPE"],
                        num_workers,
                        batch_size,
                    )
                    results.append(
                        (
                            cancer_subtype,
                            "MSI_TYPE",
                            msi_score,
                            weights_label(model_map[cancer_subtype]["MSI_TYPE"]),
                        )
                    )
                    logger.info(
                        f"cancer_subtype: {cancer_subtype}  target: MSI score: {msi_score}"
                    )
                    # If MSI score is high, skip MSS models
                    if msi_score >= 0.5:
                        logger.info(
                            f"Skipping MSS models for {cancer_subtype} due to high MSI score"
                        )
                        continue
                    else:
                        logger.info(
                            f"Running MSS models for {cancer_subtype} due to low MSI score"
                        )
                except Exception as exc:
                    logger.error(
                        f"Unable to run model for {cancer_subtype} target MSI_TYPE\n{exc}"
                    )
                    # Keep a row with a missing probability so the failure is visible
                    results.append(
                        (
                            cancer_subtype,
                            "MSI_TYPE",
                            float("nan"),
                            weights_label(model_map[cancer_subtype]["MSI_TYPE"]),
                        )
                    )
                    # MSS-specific models are only valid for MSS cases; with MSI
                    # status unknown, skip them rather than report them ungated.
                    continue

            for target, model in sorted(model_map[cancer_subtype].items()):
                # Skip MSI_TYPE model, already run above
                if target == "MSI_TYPE":
                    continue
                try:
                    score = run_model(device, dataset, model, num_workers, batch_size)
                    results.append(
                        (cancer_subtype, target, score, weights_label(model))
                    )
                    logger.info(
                        f"cancer_subtype: {cancer_subtype}  target: {target}  score: {score}"
                    )
                except Exception as exc:
                    logger.error(
                        f"Unable to run model for {cancer_subtype} target {target}\n{exc}"
                    )
                    # Keep a row with a missing probability so the failure is visible
                    results.append(
                        (cancer_subtype, target, float("nan"), weights_label(model))
                    )
    df = pd.DataFrame(results, columns=RESULT_COLUMNS)

    return df


def run_with_models(
    features: np.ndarray,
    aeon_results: Optional[pd.DataFrame] = None,
    cancer_subtype_codes: List[str] = None,
    model_cache=None,
    model_map_path: str = None,
    metastatic: bool = False,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    paladin_weights: str = DEFAULT_PALADIN_WEIGHTS,
):
    """Run Paladin inference using pre-loaded models from ModelCache (for batch processing).

    This function is optimized for batch processing where models are managed by
    a ModelCache instead of being loaded fresh for each slide.

    Args:
        features: NumPy array of tile features extracted from the WSI
        aeon_results: DataFrame with Aeon predictions (Cancer Subtype, Confidence)
        cancer_subtype_codes: List of OncoTree codes if cancer subtype is known
        model_cache: ModelCache instance managing pre-loaded models
        model_map_path: Path to CSV file mapping subtypes/targets to model paths
        metastatic: Whether the slide is from a metastatic site
        batch_size: Batch size for inference
        num_workers: Ignored (features are in memory; kept for compatibility)
        paladin_weights: "ats" (default) or "subtype"; see load_model_map

    Returns:
        DataFrame with columns: Cancer Subtype, Target, Score

    Note:
        Either aeon_results or cancer_subtype_codes must be provided.
        model_cache and model_map_path are required.
    """
    # Import here to avoid circular dependency
    from mosaic.model_manager import load_paladin_model_for_inference

    if aeon_results is not None:
        aeon_scores = load_aeon_scores(aeon_results)
        target_cancer_subtypes = select_cancer_subtypes(aeon_scores)
    else:
        target_cancer_subtypes = cancer_subtype_codes

    # Build a dataset to feed to the model
    site = SiteType.METASTASIS if metastatic else SiteType.PRIMARY

    dataset = TileFeatureTensorDataset(
        tile_features=features,
        site_type=site,
        n_max_tiles=DEFAULT_N_MAX_TILES,
    )

    device = model_cache.device
    results = []

    if model_map_path:
        model_map = load_model_map(model_map_path, weights=paladin_weights)
        for cancer_subtype in target_cancer_subtypes:
            if cancer_subtype not in model_map:
                logger.warning(f"Warning: no models found for {cancer_subtype}")
                continue

            if "MSI_TYPE" in model_map[cancer_subtype]:
                # Run MSI_TYPE model first, to determine if we should run other/MSS models
                logger.info(f"Running MSI_TYPE model for {cancer_subtype} first")
                try:
                    model_path = Path(model_map[cancer_subtype]["MSI_TYPE"])
                    model = load_paladin_model_for_inference(model_cache, model_path)

                    msi_score = run_model_with_preloaded(
                        device,
                        dataset,
                        model,
                        num_workers,
                        batch_size,
                    )

                    # On T4, aggressively clean up
                    if model_cache.aggressive_memory_mgmt:
                        del model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    results.append(
                        (
                            cancer_subtype,
                            "MSI_TYPE",
                            msi_score,
                            weights_label(model_path),
                        )
                    )
                    logger.info(
                        f"cancer_subtype: {cancer_subtype}  target: MSI score: {msi_score}"
                    )
                    # If MSI score is high, skip MSS models
                    if msi_score >= 0.5:
                        logger.info(
                            f"Skipping MSS models for {cancer_subtype} due to high MSI score"
                        )
                        continue
                    else:
                        logger.info(
                            f"Running MSS models for {cancer_subtype} due to low MSI score"
                        )
                except Exception as exc:
                    logger.error(
                        f"Unable to run model for {cancer_subtype} target MSI_TYPE\n{exc}"
                    )
                    # Keep a row with a missing probability so the failure is visible
                    results.append(
                        (
                            cancer_subtype,
                            "MSI_TYPE",
                            float("nan"),
                            weights_label(model_path),
                        )
                    )
                    # MSS-specific models are only valid for MSS cases; with MSI
                    # status unknown, skip them rather than report them ungated.
                    continue

            for target, model_path_str in sorted(model_map[cancer_subtype].items()):
                # Skip MSI_TYPE model, already run above
                if target == "MSI_TYPE":
                    continue
                try:
                    model_path = Path(model_path_str)
                    model = load_paladin_model_for_inference(model_cache, model_path)

                    score = run_model_with_preloaded(
                        device, dataset, model, num_workers, batch_size
                    )

                    # On T4, aggressively clean up
                    if model_cache.aggressive_memory_mgmt:
                        del model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    results.append(
                        (cancer_subtype, target, score, weights_label(model_path))
                    )
                    logger.info(
                        f"cancer_subtype: {cancer_subtype}  target: {target}  score: {score}"
                    )
                except Exception as exc:
                    logger.error(
                        f"Unable to run model for {cancer_subtype} target {target}\n{exc}"
                    )
                    # Keep a row with a missing probability so the failure is visible
                    results.append(
                        (
                            cancer_subtype,
                            target,
                            float("nan"),
                            weights_label(model_path),
                        )
                    )

    df = pd.DataFrame(results, columns=RESULT_COLUMNS)

    return df


def parse_args():
    parser = ArgumentParser(description="Run Paladin inference on a single slide")
    parser.add_argument(
        "-i",
        "--features-path",
        required=True,
        help="Pathname to a .pt file with optimus embeddings for this slide",
    )
    parser.add_argument(
        "-o",
        "--output-path",
        help="The filename for the Paladin predictions file (CSV)",
        required=True,
    )
    parser.add_argument(
        "-c",
        "--cancer-subtype-codes",
        help="One or more cancer_subtypes (OncoTree codes, comma-separated)",
    )
    parser.add_argument(
        "-a",
        "--aeon-predictions-path",
        help="Pathname to an aeon-predictions file (CSV) for this slide",
    )
    parser.add_argument(
        "-mm",
        "--model-map-path",
        help="A CSV file mapping cancer subtypes and targets to Paladin models (.pkl files). Contains columns 'cancer_subtype', 'target_name', and 'model_path'.",
    )
    parser.add_argument(
        "-m",
        "--model-path",
        help="The filename for a Paladin model to run inference with",
    )
    parser.add_argument(
        "--metastatic", action="store_true", help="Tissue is from a metastatic site"
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help="Number of workers for data loading",
    )
    parser.add_argument("--use-cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "--paladin-weights",
        choices=PALADIN_WEIGHTS,
        default=DEFAULT_PALADIN_WEIGHTS,
        help="Paladin weights from the model map: pan-cancer ATS (default) or "
        "subtype-specific",
    )
    opt = parser.parse_args()

    if opt.cancer_subtype_codes and opt.aeon_predictions_path:
        raise UsageError(
            "You may specify either --codes or --aeon-predictions-path, but not both."
        )

    if opt.cancer_subtype_codes:
        opt.cancer_subtype_codes = opt.cancer_subtype_codes.split(",")

    if opt.model_path is None and opt.model_map_path is None:
        raise UsageError("You must specify either --model-path or --model-map-path")

    return opt


def main():
    opt = parse_args()
    features = torch.load(opt.features_path)
    logger.info(f"Loaded features from {opt.features_path}")
    aeon_results = None
    if opt.aeon_predictions_path:
        aeon_results = pd.read_csv(opt.aeon_predictions_path)
        logger.info(f"Loaded Aeon results from {opt.aeon_predictions_path}")
    df = run(
        features=features,
        aeon_results=aeon_results,
        cancer_subtype_codes=opt.cancer_subtype_codes,
        model_map_path=opt.model_map_path,
        model_path=opt.model_path,
        metastatic=opt.metastatic,
        batch_size=opt.batch_size,
        num_workers=opt.num_workers,
        use_cpu=opt.use_cpu,
        paladin_weights=opt.paladin_weights,
    )
    df.to_csv(opt.output_path, index=False)
    logger.info(f"Wrote {opt.output_path}")


if __name__ == "__main__":
    main()
