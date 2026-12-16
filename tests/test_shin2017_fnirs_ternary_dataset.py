"""Behavioral tests for the Shin2017FnirsTernary dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.shin2017_fnirs_ternary import Shin2017FnirsTernary

SUBJECTS = list(range(1, 16))


@pytest.fixture(scope="module")
def subject_data():
    return Shin2017FnirsTernary().get_data(subjects=[1])


@pytest.mark.data
def test_raw_properties(subject_data):
    raw = subject_data[1]["0fnirs"]["0"]
    assert list(subject_data[1]) == ["0fnirs"]
    assert raw.info["sfreq"] == pytest.approx(8.138, abs=1e-3)
    assert len(mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")) == 408
    # The paper gives 15, 21.2, 30 and 33.5 mm separations.
    picks = mne.pick_types(raw.info, fnirs=True)
    distances = mne.preprocessing.nirs.source_detector_distances(raw.info, picks)
    counts = {
        mm: int(np.sum(np.abs(distances * 1e3 - mm) < 1) / 2)
        for mm in (15, 21.2, 30, 33.5)
    }
    assert counts == {15: 52, 21.2: 36, 30: 68, 33.5: 48}


@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.data
def test_all_subjects_load(subject):
    runs = Shin2017FnirsTernary().get_data(subjects=[subject])[subject]["0fnirs"]
    assert list(runs) == ["0", "1", "2"]
    for raw in runs.values():
        assert isinstance(raw, mne.io.BaseRaw)
        labels = raw.get_data(picks="Stim").ravel().astype(int)
        assert np.bincount(labels)[1:].tolist() == [10, 10, 10]
