"""Tests for the Lee2022FnirsMI dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.lee2022_fnirs_mi import Lee2022FnirsMI
from fnirsatlas.paradigms import FNIRSClassification

SUBJECTS = list(range(1, 8))
EVENTS = {"reaching": 1, "grasping": 2, "lifting": 3, "twisting": 4}
SFREQ = 7.8125
N_PAIRS = 12


@pytest.fixture(scope="module")
def data():
    return Lee2022FnirsMI().get_data(subjects=[1])


def _stim_labels(raw):
    stim = raw.get_data(picks="Stim").ravel()
    return stim[stim > 0].astype(int)


@pytest.mark.data
class TestRealSubjectData:
    @pytest.fixture(scope="class")
    @classmethod
    def raw(cls, data):
        return data[1]["0fnirs"]["0"]

    def test_structure(self, data):
        assert list(data) == [1]
        assert list(data[1]) == ["0fnirs"]
        assert list(data[1]["0fnirs"]) == ["0", "1", "2"]

    def test_recording_properties(self, raw):
        assert raw.info["sfreq"] == pytest.approx(SFREQ)
        assert len(mne.pick_types(raw.info, fnirs="hbo")) == N_PAIRS
        assert len(mne.pick_types(raw.info, fnirs="hbr")) == N_PAIRS
        assert raw.ch_names[:4] == ["S1_D1 hbo", "S1_D1 hbr", "S1_D2 hbo", "S1_D2 hbr"]
        assert raw.ch_names[-1] == "Stim"
        assert raw.n_times == 6860

    def test_signal_is_molar_hemoglobin(self, raw):
        hbo = raw.get_data(picks="hbo")
        hbr = raw.get_data(picks="hbr")
        assert np.isfinite(hbo).all() and np.isfinite(hbr).all()
        # BBCI references concentration changes to the first sample.
        assert np.all(hbo[:, 0] == 0)
        # Changes are within micromolar and HbO varies more than HbR.
        assert np.abs(hbo).max() < 1e-5
        assert hbo.std() > 2 * hbr.std()

    def test_events(self, raw):
        labels = _stim_labels(raw)
        assert len(labels) == 40
        assert dict(zip(*np.unique(labels, return_counts=True))) == {
            1: 10,
            2: 10,
            3: 10,
            4: 10,
        }
        # The first imagery onset follows cue "Reash" in the source markers.
        assert labels[0] == EVENTS["reaching"]

    def test_epochs(self):
        paradigm = FNIRSClassification(events=list(EVENTS))
        _, labels, _ = paradigm.get_data(Lee2022FnirsMI(), subjects=[1])
        # Run 2 ends 13.3 s after its last onset, before the epoch ends.
        assert len(labels) == 119
        assert set(labels) == set(EVENTS)


@pytest.mark.data
class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        runs = Lee2022FnirsMI().get_data(subjects=[subject])[subject]["0fnirs"]
        assert list(runs) == ["0", "1", "2"]
        for raw in runs.values():
            assert raw.info["sfreq"] == pytest.approx(SFREQ)
            assert len(raw.ch_names) == 2 * N_PAIRS + 1
            assert np.isfinite(raw.get_data(picks=["hbo", "hbr"])).all()
            # Also holds for sub-02 run-1, where a corrupted ready marker
            # reads as a second cue.
            assert np.bincount(_stim_labels(raw)).tolist() == [0, 10, 10, 10, 10]
