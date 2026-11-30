"""Test dl pipelines"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from fnirsatlas.benchmark import load_pipeline_file

pytest.importorskip("torch")


@pytest.mark.parametrize(
    ("filename", "name"),
    [
        ("eegnet.py", "EEGNet"),
        ("lstm.py", "LSTM"),
        ("cnn2a.py", "CNN2a"),
        ("dcn.py", "DCN"),
        ("fnirs_transformer.py", "fNIRS-T"),
        ("fnirsnet23.py", "fNIRSNet23"),
        ("fnirsnet24.py", "fNIRSNet24"),
    ],
)
@pytest.mark.parametrize("n_times", [64, 76])
def test_model_pipeline_fits(filename, name, n_times):
    path = Path(__file__).parents[1] / "pipelines" / "dl" / filename
    (config,) = load_pipeline_file(path)
    assert config["name"] == name
    pipeline = clone(config["pipeline"]).set_params(
        fnirsclassifier__max_epochs=20,
        fnirsclassifier__batch_size=2,
        fnirsclassifier__device="cpu",
    )
    X = np.random.default_rng(0).normal(size=(5, 8, n_times))
    labels = np.array(["left", "right", "rest", "left", "right"])

    pipeline.fit(X, labels)
    probabilities = pipeline.predict_proba(X)

    classifier = pipeline[-1]
    assert classifier.optimizer_.param_groups[0]["lr"] == pytest.approx(
        classifier.lr / 2
    )
    assert classifier.input_shape_ == (2, 4, n_times)
    assert probabilities.shape == (5, 3)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    assert pipeline.predict(X[:1]).shape == (1,)
