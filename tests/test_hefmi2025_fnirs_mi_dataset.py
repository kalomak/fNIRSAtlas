"""Behavioral tests for the HEFMI-ICH fNIRS dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.hefmi2025_fnirs_mi import (
    EVENTS,
    FILE_IDS,
    Hefmi2025FnirsMI,
)
from fnirsatlas.paradigms import FNIRSClassification


@pytest.fixture(scope="module")
def raw():
    return Hefmi2025FnirsMI().get_data(subjects=[1])[1]["0fnirs"]["0"]


def test_dataset_is_registered():
    assert any(
        isinstance(dataset, Hefmi2025FnirsMI)
        for dataset in FNIRSClassification().datasets
    )


@pytest.mark.data
def test_raw_properties(raw):
    assert raw.info["sfreq"] == 11
    assert len(mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")) == 270
    assert raw.ch_names[:6] == [
        "S1_D1 730",
        "S1_D1 808",
        "S1_D1 850",
        "S1_D6 730",
        "S1_D6 808",
        "S1_D6 850",
    ]
    assert raw.ch_names[-1] == "Stim"


@pytest.mark.data
def test_montage_is_3d(raw):
    picks = mne.pick_types(raw.info, fnirs=True)
    distances = mne.preprocessing.nirs.source_detector_distances(raw.info, picks)
    assert np.all((distances > 0.015) & (distances < 0.04))
    locations = np.array([raw.info["chs"][pick]["loc"][3:9] for pick in picks])
    radii = np.linalg.norm(locations.reshape(-1, 3), axis=1)
    assert np.all((radii > 0.07) & (radii < 0.13))
    assert np.ptp(locations[:, 2]) > 0.05


@pytest.mark.data
def test_events(raw):
    stim = raw.get_data(picks="Stim").ravel()
    assert dict(zip(*np.unique(stim[stim > 0], return_counts=True))) == {
        1.0: 15,
        2.0: 15,
    }
    assert set(raw.annotations.description) == set(EVENTS)


@pytest.mark.manual
@pytest.mark.parametrize("subject", range(1, 38))
def test_all_subjects_load(subject):
    data = Hefmi2025FnirsMI().get_data(subjects=[subject])
    assert set(data[subject]["0fnirs"]) == {
        str(run) for run in range(len(FILE_IDS[subject - 1]))
    }
