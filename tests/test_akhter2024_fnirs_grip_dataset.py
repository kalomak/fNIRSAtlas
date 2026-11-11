"""Tests for the Akhter2024FnirsGrip dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.akhter2024_fnirs_grip import Akhter2024FnirsGrip

pytestmark = pytest.mark.data

SUBJECTS = list(range(1, 21))
SFREQ = 10.17252604166667


@pytest.fixture(scope="module")
def data():
    return Akhter2024FnirsGrip().get_data(subjects=[1])


def test_raw_properties(data):
    raw = data[1]["0fnirs"]["0"]
    assert raw.info["sfreq"] == pytest.approx(SFREQ)
    assert raw.get_channel_types().count("fnirs_cw_amplitude") == 40
    assert raw.get_channel_types().count("stim") == 1
    assert raw.ch_names[:4] == [
        "S1_D1 760",
        "S1_D1 850",
        "S1_D2 760",
        "S1_D2 850",
    ]


def test_events(data):
    stim = data[1]["0fnirs"]["0"].get_data(picks="Stim").ravel()
    labels = stim[stim > 0].astype(int)
    assert dict(zip(*np.unique(labels, return_counts=True))) == {1: 10, 2: 10}


def test_rest_onsets_are_shifted_into_rest_period(tmp_path):
    labels = np.concatenate([[0] * 3] + [[1] * 10 + [0] * 20] * 10)
    values = np.zeros((len(labels), 21))
    values[:, 20] = labels
    path = tmp_path / "labels.csv"
    np.savetxt(path, values, delimiter=",")

    annotations = Akhter2024FnirsGrip._read_annotations(path, sfreq=1)

    assert annotations.onset[:2].tolist() == [3, 18]
    assert annotations.duration.tolist() == [10] * 20


@pytest.mark.parametrize("subject", SUBJECTS)
def test_all_subjects_load(subject):
    data = Akhter2024FnirsGrip().get_data(subjects=[subject])
    raw = data[subject]["0fnirs"]["0"]
    assert isinstance(raw, mne.io.BaseRaw)
    assert len(raw.ch_names) == 41
