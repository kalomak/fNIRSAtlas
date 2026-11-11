"""Tests for the Guerin2023FnirsME dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.guerin2023_fnirs_me import Guerin2023FnirsME

SUBJECTS = list(range(1, 27))
SFREQ = 1 / 0.22
N_PAIRS = 43
WAVELENGTHS = [780.0, 805.0, 830.0]


@pytest.fixture(scope="module")
def data():
    return Guerin2023FnirsME().get_data(subjects=[1])


def _stim_events(raw):
    stim = raw.get_data(picks="Stim").ravel()
    return raw.times[stim > 0], stim[stim > 0].astype(int)


@pytest.mark.data
class TestRealSubjectData:
    @pytest.fixture(scope="class")
    @classmethod
    def runs(cls, data):
        return data[1]["0fnirs"]

    def test_structure(self, data):
        assert list(data) == [1]
        assert list(data[1]) == ["0fnirs"]
        assert list(data[1]["0fnirs"]) == ["0", "1"]

    def test_recording_properties(self, runs):
        raw = runs["0"]
        assert raw.info["sfreq"] == pytest.approx(SFREQ)
        picks = mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")
        assert len(picks) == 3 * N_PAIRS
        assert raw.ch_names[:3] == ["S1_D1 780", "S1_D1 805", "S1_D1 830"]
        assert raw.ch_names[-1] == "Stim"
        wavelengths = sorted({raw.info["chs"][p]["loc"][9] for p in picks})
        assert wavelengths == WAVELENGTHS
        assert raw.times[-1] == pytest.approx(851.84)

    def test_montage_distances(self, runs):
        distances = mne.preprocessing.nirs.source_detector_distances(
            runs["0"].info, picks="fnirs_cw_amplitude"
        )
        assert distances.min() == pytest.approx(0.026, abs=1e-3)
        assert distances.max() == pytest.approx(0.037, abs=1e-3)

    def test_signal_is_positive_intensity(self, runs):
        data = runs["0"].get_data(picks="fnirs_cw_amplitude")
        assert np.isfinite(data).all()
        assert (data > 0).all()

    def test_drawing_events(self, runs):
        # S301 drawing: blocks of three trials at 600, 1200 and 300 ms periods.
        _, labels = _stim_events(runs["0"])
        assert labels.tolist() == [2] * 3 + [1] * 3 + [3] * 3

    def test_walking_events(self, runs):
        # S301 walking order in the released cond_walking.R: 1200, 300, 600 ms.
        _, labels = _stim_events(runs["1"])
        assert labels.tolist() == [4] * 3 + [6] * 3 + [5] * 3


@pytest.mark.data
class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        runs = Guerin2023FnirsME().get_data(subjects=[subject])[subject]["0fnirs"]
        for run, codes in (("0", [1, 2, 3]), ("1", [4, 5, 6])):
            raw = runs[run]
            assert raw.info["sfreq"] == pytest.approx(SFREQ)
            assert len(raw.ch_names) == 3 * N_PAIRS + 1
            assert np.isfinite(raw.get_data(picks="fnirs_cw_amplitude")).all()
            _, labels = _stim_events(raw)
            assert sorted(labels.tolist()) == [c for c in codes for _ in range(3)]
