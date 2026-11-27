"""Tests for the sklearn-compatible fNIRS neural classifier."""

import mne
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

torch = pytest.importorskip("torch")
from torch import nn

from fnirsatlas.pipelines.dl import FNIRSClassifier


class TinyNet(nn.Module):
    def __init__(self, n_channels, n_times, n_outputs, n_chromophores=1, hidden=4):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.n_outputs = n_outputs
        self.n_chromophores = n_chromophores
        self.hidden = hidden
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_chromophores * n_channels * n_times, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, X):
        if X.ndim != 4:
            raise ValueError(f"Expected 4D input, got {X.ndim}D")
        return self.layers(X)


@pytest.mark.parametrize(
    ("shape", "n_chromophores"), [((8, 4, 16), 1), ((8, 2, 4, 16), 2)]
)
def test_classifier_clones_and_infers_module_dimensions(shape, n_chromophores):
    X = np.random.default_rng(0).normal(size=shape)
    y = np.array(["left", "right"] * 4)
    classifier = FNIRSClassifier(
        module=TinyNet,
        module__hidden=3,
        max_epochs=1,
        batch_size=4,
        device="cpu",
        random_state=0,
    )
    fitted = clone(classifier).fit(X, y)
    probabilities = fitted.predict_proba(X)
    assert fitted.module_.n_channels == 4
    assert fitted.module_.n_times == 16
    assert fitted.module_.n_outputs == 2
    assert fitted.module_.n_chromophores == n_chromophores
    assert fitted.n_features_in_ == np.prod(shape[1:])
    assert fitted.module_.hidden == 3
    assert next(fitted.module_.parameters()).dtype == torch.float32
    assert probabilities.shape == (8, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    assert set(fitted.predict(X)) <= {"left", "right"}


def test_classifier_reports_multidimensional_input_and_unfitted_prediction():
    classifier = FNIRSClassifier(module=TinyNet)
    tags = classifier.__sklearn_tags__()
    assert tags.input_tags.three_d_array
    assert not tags.input_tags.two_d_array
    with pytest.raises(NotFittedError):
        classifier.predict(np.ones((2, 4, 16)))


def test_classifier_steps_learning_rate_scheduler_after_each_epoch():
    X = np.random.default_rng(0).normal(size=(8, 4, 16))
    y = np.array([0, 1] * 4)
    classifier = FNIRSClassifier(
        module=TinyNet,
        scheduler=torch.optim.lr_scheduler.StepLR,
        scheduler__step_size=1,
        scheduler__gamma=0.5,
        lr=0.01,
        max_epochs=2,
        batch_size=4,
        device="cpu",
        random_state=0,
    )
    fitted = classifier.fit(X, y)
    assert fitted.optimizer_.param_groups[0]["lr"] == pytest.approx(0.0025)


def test_classifier_fits_and_predicts_mne_epochs():
    X = np.random.default_rng(0).normal(size=(8, 4, 16))
    info = mne.create_info(
        [f"S{channel}_D{channel} hbo" for channel in range(4)],
        5.0,
        ["hbo"] * 4,
    )
    metadata = pd.DataFrame({"subject": [1] * 8})
    epochs = mne.EpochsArray(
        X,
        info,
        events=np.column_stack([np.arange(8) * 16, np.zeros(8, dtype=int), [1, 2] * 4]),
        event_id={"left": 1, "right": 2},
        metadata=metadata,
        verbose=False,
    )
    classifier = FNIRSClassifier(
        module=TinyNet,
        unit_factor=2.0,
        max_epochs=1,
        batch_size=4,
        device="cpu",
        random_state=0,
    )
    fitted = classifier.fit(epochs, y=None)
    np.testing.assert_array_equal(fitted.classes_, ["left", "right"])
    assert fitted.metadata_.equals(metadata)
    assert fitted.info_["ch_names"] == epochs.ch_names
    assert fitted.predict(epochs).shape == (8,)


def test_classifier_partial_fit_continues_from_fitted_weights():
    rng = np.random.default_rng(0)
    X, X_new = rng.normal(size=(8, 4, 16)), rng.normal(size=(6, 4, 16))
    y, y_new = np.array(["left", "right"] * 4), np.array(["right"] * 6)
    classifier = FNIRSClassifier(
        module=TinyNet, max_epochs=1, batch_size=4, device="cpu", random_state=0
    ).fit(X, y)
    module = classifier.module_
    before = [p.detach().clone() for p in module.parameters()]
    classifier.partial_fit(X_new, y_new, lr=0.1, max_epochs=3)
    assert classifier.module_ is module
    assert classifier.optimizer_.param_groups[0]["lr"] == 0.1
    assert any(not torch.equal(a, b) for a, b in zip(before, module.parameters()))
    assert list(classifier.classes_) == ["left", "right"]
    classifier.partial_fit(
        X_new, y_new, optimizer=torch.optim.SGD, optimizer__momentum=0.9
    )
    assert isinstance(classifier.optimizer_, torch.optim.SGD)
    params = classifier.get_params()
    assert (params["lr"], params["max_epochs"]) == (1e-2, 1)
    assert params["optimizer"] is torch.optim.Adam
    assert "optimizer__momentum" not in params
    with pytest.raises(ValueError, match="Invalid"):
        classifier.partial_fit(X_new, y_new, epochs=3)
    with pytest.raises(ValueError, match="unseen"):
        classifier.partial_fit(X_new, np.array(["up"] * 6))
    fresh = FNIRSClassifier(module=TinyNet, device="cpu").partial_fit(X, y)
    assert fresh.predict(X).shape == (8,)


def test_classifier_draws_trials_in_proportion_to_sample_weight():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4, 16))
    y = np.array(["left", "right"] * 20)
    classifier = FNIRSClassifier(
        module=TinyNet, max_epochs=20, batch_size=8, device="cpu", random_state=0
    )
    classifier.fit(X, y, sample_weight=(y == "left").astype(float))
    assert set(classifier.predict(X)) == {"left"}
