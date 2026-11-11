"""Behavioral tests for the Khan2026 fNIRS dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.khan2026_fnirs_finger import EVENTS, Khan2026FnirsFinger
from fnirsatlas.paradigms import FNIRSClassification


def test_dataset_is_registered():
    assert any(
        isinstance(dataset, Khan2026FnirsFinger)
        for dataset in FNIRSClassification().datasets
    )


@pytest.fixture(scope="module")
def standard_raw():
    return Khan2026FnirsFinger().get_data(subjects=[1])[1]["0fnirs"]["1run"]


@pytest.mark.data
@pytest.mark.manual
def test_standard_raw_properties(standard_raw):
    assert standard_raw.info["sfreq"] == pytest.approx(3.90625)
    assert len(mne.pick_types(standard_raw.info, fnirs="fnirs_cw_amplitude")) == 96
    assert standard_raw.ch_names[:4] == [
        "S1_D1 760",
        "S1_D1 850",
        "S1_D3 760",
        "S1_D3 850",
    ]
    distances = mne.preprocessing.nirs.source_detector_distances(standard_raw.info)
    assert np.all((distances > 0.025) & (distances < 0.042))
    picks = mne.pick_types(standard_raw.info, fnirs=True)
    positions = np.array([standard_raw.info["chs"][pick]["loc"][:3] for pick in picks])
    # Head frame: channels on both sides of the origin, within head radius.
    assert positions[:, 0].min() < -0.05 and positions[:, 0].max() > 0.05
    assert np.all(np.linalg.norm(positions, axis=1) < 0.16)


@pytest.mark.data
@pytest.mark.manual
def test_standard_events(standard_raw):
    assert set(standard_raw.annotations.description) == set(EVENTS)
    assert len(standard_raw.annotations) == 15
    stim = standard_raw.get_data(picks="Stim").ravel()
    assert dict(zip(*np.unique(stim[stim > 0], return_counts=True))) == {
        float(code): 3 for code in EVENTS.values()
    }


@pytest.mark.data
@pytest.mark.manual
def test_subject_25():
    raw = Khan2026FnirsFinger().get_data(subjects=[25])[25]["0fnirs"]["1run"]
    assert raw.info["sfreq"] == pytest.approx(10.1725260416668)
    assert set(raw.annotations.description) == set(EVENTS)
    assert len(raw.annotations) == 15


@pytest.mark.data
@pytest.mark.manual
@pytest.mark.parametrize("subject", range(1, 26))
def test_all_subjects_load(subject):
    runs = Khan2026FnirsFinger().get_data(subjects=[subject])[subject]["0fnirs"]
    assert runs
    assert all(isinstance(raw, mne.io.BaseRaw) for raw in runs.values())
