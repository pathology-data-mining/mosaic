"""Pin the marker classifier's predictions across scikit-learn versions.

The classifier was pickled with scikit-learn 1.2.2 and runs under 1.7.2
(Python 3.10, the Docker image) and 1.8.0 (Python 3.11); its predictions were
identical under all three. Runs with the golden-value suite
(`pytest tests/e2e --e2e`, needs the downloaded model), so run it after any
scikit-learn upgrade.
"""

import numpy as np
import pytest

from mosaic.data_directory import get_data_directory
from mosaic.model_loading import load_marker_classifier

PATH = get_data_directory() / "marker_classifier.pkl"
EXPECTED = [
    0.1257243962,
    0.1315665371,
    0.7307398692,
    0.6634558243,
    0.3847215213,
    0.9875875429,
]


@pytest.mark.skipif(not PATH.exists(), reason="marker classifier not downloaded")
def test_marker_classifier_predictions_are_unchanged():
    model = load_marker_classifier(PATH)
    features = np.random.default_rng(0).normal(0, 1, size=(6, 768)).astype(np.float32)
    np.testing.assert_allclose(
        model.predict_proba(features)[:, 1], EXPECTED, rtol=0, atol=1e-8
    )


@pytest.mark.skipif(not PATH.exists(), reason="marker classifier not downloaded")
def test_loading_it_does_not_warn_about_the_scikit_learn_version(recwarn):
    load_marker_classifier(PATH)
    assert not [w for w in recwarn if "InconsistentVersion" in type(w.message).__name__]
