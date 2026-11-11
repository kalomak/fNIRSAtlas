"""Tests for the Mukli2021FnirsSleep dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.mukli2021_fnirs_sleep import Mukli2021FnirsSleep

SUBJECTS = [1, *range(3, 11)]
SESSIONS = ["0before", "1after"]
SFREQ = 3.90625
N_PAIRS = 40
# Blocks alternate left and right, starting left.
LABELS = [1, 2, 1, 2, 1, 2]


@pytest.fixture(scope="module")
def data():
    return Mukli2021FnirsSleep().get_data(subjects=[3])


def _stim_labels(raw):
    stim = raw.get_data(picks="Stim").ravel()
    return stim[stim > 0].astype(int).tolist()


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    @pytest.fixture(scope="class")
    @classmethod
    def raw(cls, data):
        return data[3]["0before"]["0"]

    def test_structure(self, data):
        assert list(data) == [3]
        assert list(data[3]) == SESSIONS
        assert all(list(runs) == ["0"] for runs in data[3].values())

    def test_recording_properties(self, raw):
        assert raw.info["sfreq"] == SFREQ
        fnirs = mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")
        assert len(fnirs) == 2 * N_PAIRS
        assert raw.ch_names[:2] == ["S1_D1 760", "S1_D1 850"]
        assert raw.ch_names[-1] == "Stim"

    def test_source_detector_distances(self, raw):
        picks = mne.pick_types(raw.info, fnirs=True)
        distances = mne.preprocessing.nirs.source_detector_distances(raw.info, picks)
        assert np.all((distances > 0.025) & (distances < 0.047))
        positions = np.array([raw.info["chs"][pick]["loc"][:3] for pick in picks])
        # Head frame: channels on both sides of the origin, within head radius.
        assert positions[:, 0].min() < -0.05 and positions[:, 0].max() > 0.05
        assert np.all(np.linalg.norm(positions, axis=1) < 0.16)

    def test_signal_is_finite_and_nonzero(self, raw):
        data = raw.get_data(picks="fnirs_cw_amplitude")
        assert np.isfinite(data).all()
        assert np.any(data != 0, axis=1).all()

    def test_events(self, raw):
        assert _stim_labels(raw) == LABELS
        # Block onsets are 25 s apart in the source triggers.
        assert np.allclose(np.diff(raw.annotations.onset), 25, atol=0.3)


@pytest.mark.data
@pytest.mark.manual
class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        sessions = Mukli2021FnirsSleep().get_data(subjects=[subject])[subject]
        assert list(sessions) == SESSIONS
        for runs in sessions.values():
            raw = runs["0"]
            assert raw.info["sfreq"] == SFREQ
            assert len(raw.ch_names) == 2 * N_PAIRS + 1
            assert np.isfinite(raw.get_data(picks="fnirs_cw_amplitude")).all()
            assert _stim_labels(raw) == LABELS
