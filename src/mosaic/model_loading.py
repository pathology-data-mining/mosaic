"""Loading the pickled models (Aeon, Paladin, marker classifier).

The models are distributed as pickles from the pinned model repository (see
model_versions.py); this module only centralizes how they are unpickled.
Some were saved with their tensors on a GPU, and unpickling those on a machine
without CUDA fails with "Attempting to deserialize object on a CUDA device".
When CUDA is unavailable the tensors are loaded onto the CPU instead; with
CUDA, loading is unchanged.
"""

import contextlib
import io
import pickle  # nosec - trusted, pinned model files only
import threading
import warnings
from pathlib import Path

import torch

# Unpickling a tensor's storage calls torch.storage._load_from_bytes, which has
# no map_location; swapping it is the only hook for plain pickles. It is module
# state (as is the warnings filter), so model loads are serialized.
# pylint: disable=protected-access
_load_lock = threading.RLock()


@contextlib.contextmanager
def _tensors_onto_cpu():
    original = torch.storage._load_from_bytes

    def load_on_cpu(b):
        return torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)

    torch.storage._load_from_bytes = load_on_cpu
    try:
        yield
    finally:
        torch.storage._load_from_bytes = original


def load_pickled_model(path: str | Path):
    """Unpickle a model file; GPU-saved tensors load onto the CPU without CUDA."""
    with _load_lock:
        return _unpickle(path)


def _unpickle(path):
    """Caller holds _load_lock."""
    with open(path, "rb") as f:
        if torch.cuda.is_available():
            return pickle.load(f)  # nosec
        with _tensors_onto_cpu():
            return pickle.load(f)  # nosec


def load_marker_classifier(path: str | Path):
    """Load the marker classifier (a sigmoid-calibrated LogisticRegression).

    It was pickled with scikit-learn 1.2.2, so newer versions warn
    (InconsistentVersionWarning) on every load. Its predictions are identical
    under 1.2.2, 1.7.2 (Python 3.10, the Docker image) and 1.8.0 (Python 3.11);
    tests/e2e/test_marker_classifier.py pins them (run with the golden suite,
    --e2e, after any scikit-learn upgrade).
    """
    try:
        from sklearn.exceptions import InconsistentVersionWarning
    except ImportError:  # scikit-learn < 1.3
        InconsistentVersionWarning = UserWarning  # noqa: N806
    # catch_warnings changes process-wide state; serialize it like the swap
    with _load_lock, warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        return _unpickle(path)
