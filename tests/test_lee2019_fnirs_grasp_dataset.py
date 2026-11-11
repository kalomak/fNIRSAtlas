"""Tests for the Lee2019FnirsGrasp dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.lee2019_fnirs_grasp import Lee2019FnirsGrasp
from fnirsatlas.paradigms import FNIRSClassification

SUBJECTS = list(range(1, 8))
EVENTS = {"rest": 1, "hand_closing": 2}
SFREQ = 1 / 0.12
N_CHANNELS = 9
# Hand closing starts at 65 s and repeats every 50 s. Rest follows 29 s later.
CLOSING_ONSETS = np.arange(65, 766, 50)
LABELS = [2, 1] * 15


@pytest.fixture(scope="module")
def data():
    return Lee2019FnirsGrasp().get_data(subjects=[1])


def _stim_labels(raw):
    stim = raw.get_data(picks="Stim").ravel()
    return stim[stim > 0].astype(int).tolist()


@pytest.mark.data
class TestRealSubjectData:
    @pytest.fixture(scope="class")
    @classmethod
    def raw(cls, data):
        return data[1]["0fnirs"]["0"]

    def test_structure(self, data):
        assert list(data) == [1]
        assert list(data[1]) == ["0fnirs"]
        assert list(data[1]["0fnirs"]) == ["0"]

    def test_recording_properties(self, raw):
        assert raw.info["sfreq"] == pytest.approx(SFREQ)
        assert len(mne.pick_types(raw.info, fnirs="hbo")) == N_CHANNELS
        assert len(mne.pick_types(raw.info, fnirs="hbr")) == N_CHANNELS
        # Channels 1 and 2 of the paper's Fig. 2b share detector R1.
        assert raw.ch_names[:4] == [
            "S1_D1 hbo",
            "S1_D1 hbr",
            "S3_D1 hbo",
            "S3_D1 hbr",
        ]
        assert raw.ch_names[-1] == "Stim"
        assert raw.times[-1] == pytest.approx(810.24)

    def test_montage_has_30mm_channels(self, raw):
        for ch in raw.copy().pick("hbo").info["chs"]:
            source, detector = ch["loc"][3:6], ch["loc"][6:9]
            assert np.linalg.norm(source - detector) == pytest.approx(0.03, abs=1e-3)

    def test_signal_is_molar(self, raw):
        data = raw.get_data(picks=["hbo", "hbr"])
        assert np.isfinite(data).all()
        assert np.any(data != 0, axis=1).all()
        # Source values are within 1 mM cm, i.e. well under 1e-4 M.
        assert np.abs(data).max() < 1e-4

    def test_events(self, raw):
        assert _stim_labels(raw) == LABELS
        stim = raw.get_data(picks="Stim").ravel()
        times = raw.times[stim > 0]
        assert np.allclose(times[::2], CLOSING_ONSETS, atol=0.12)
        assert np.allclose(times[1::2], CLOSING_ONSETS + 29, atol=0.12)

    def test_all_epochs_fit(self):
        paradigm = FNIRSClassification(events=list(EVENTS))
        _, labels, _ = paradigm.get_data(Lee2019FnirsGrasp(), subjects=[2])
        assert dict(zip(*np.unique(labels, return_counts=True))) == {
            "hand_closing": 15,
            "rest": 15,
        }


@pytest.mark.data
class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        raw = Lee2019FnirsGrasp().get_data(subjects=[subject])[subject]["0fnirs"]["0"]
        assert raw.info["sfreq"] == pytest.approx(SFREQ)
        assert len(raw.ch_names) == 2 * N_CHANNELS + 1
        assert np.isfinite(raw.get_data(picks=["hbo", "hbr"])).all()
        assert _stim_labels(raw) == LABELS
