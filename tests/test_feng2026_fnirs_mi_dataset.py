"""Tests for the Feng2026FnirsMI dataset."""

from collections import Counter

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.feng2026_fnirs_mi import Feng2026FnirsMI

SUBJECTS = list(range(1, 31))
EVENTS = {
    "left_to_right": 4,
    "top_to_bottom": 5,
    "upper_left_to_lower_right": 6,
    "upper_right_to_lower_left": 7,
}
SFREQ = 1 / 0.021
N_PAIRS = 51
WAVELENGTHS = [780, 805, 830]
# Subject 7's block 2 is split into two recordings. Subject 13's block 2 and
# subject 18's block 3 are excluded.
RUNS = {7: ["0", "1", "2", "3"], 13: ["0", "1"], 18: ["0", "1"]}
TRIALS_PER_CLASS = {13: 20, 18: 20}


@pytest.fixture(scope="module")
def data():
    return Feng2026FnirsMI().get_data(subjects=[1])


def _stim_labels(raw):
    stim = raw.get_data(picks="Stim").ravel()
    return stim[stim > 0].astype(int).tolist()


def _subject_labels(sessions):
    return Counter(
        label for runs in sessions.values() for raw in runs.values()
        for label in _stim_labels(raw)
    )  # fmt: skip


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    @pytest.fixture(scope="class")
    @classmethod
    def raw(cls, data):
        return data[1]["0"]["0"]

    def test_structure(self, data):
        assert list(data) == [1]
        assert list(data[1]) == ["0"]
        assert list(data[1]["0"]) == ["0", "1", "2"]

    def test_recording_properties(self, raw):
        assert raw.info["sfreq"] == pytest.approx(SFREQ)
        picks = mne.pick_types(raw.info, fnirs="fnirs_od", exclude=[])
        assert len(picks) == len(WAVELENGTHS) * N_PAIRS
        assert raw.ch_names[:3] == ["S1_D1 780", "S1_D1 805", "S1_D1 830"]
        assert raw.ch_names[-1] == "Stim"

    def test_source_detector_distances(self, raw):
        picks = mne.pick_types(raw.info, fnirs="fnirs_od", exclude=[])
        distances = mne.preprocessing.nirs.source_detector_distances(raw.info, picks)
        assert np.all((distances > 0.025) & (distances < 0.045))

    def test_signal(self, raw):
        data = raw.get_data(picks="fnirs_od")
        assert np.isfinite(data).all()
        # Optical density is referenced to the recording mean.
        assert np.allclose(data.mean(axis=1), 0)

    def test_events(self, raw):
        # Each block holds 20 alternating straight trials, then 20 alternating
        # diagonal trials.
        labels = _stim_labels(raw)
        assert Counter(labels) == dict.fromkeys(EVENTS.values(), 10)
        assert set(labels[:20]) == {4, 5}
        assert set(labels[20:]) == {6, 7}
        # Trials within a half start every 27 s.
        onsets = raw.annotations.onset
        assert np.allclose(np.diff(onsets[:20]), 27, atol=0.1)
        assert np.allclose(np.diff(onsets[20:]), 27, atol=0.1)


@pytest.mark.data
@pytest.mark.manual
class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        sessions = Feng2026FnirsMI().get_data(subjects=[subject])[subject]
        assert list(sessions) == ["0"]
        assert list(sessions["0"]) == RUNS.get(subject, ["0", "1", "2"])
        for raw in sessions["0"].values():
            assert raw.info["sfreq"] == pytest.approx(SFREQ)
            assert len(raw.ch_names) == len(WAVELENGTHS) * N_PAIRS + 1
            assert np.isfinite(raw.get_data(picks="fnirs_od")).all()
            # Annotations span the full epoch interval, which must fit.
            annotations = raw.annotations
            assert annotations.onset.min() >= 0
            assert (annotations.onset + annotations.duration).max() <= raw.times[-1]
        n_trials = TRIALS_PER_CLASS.get(subject, 30)
        assert _subject_labels(sessions) == dict.fromkeys(EVENTS.values(), n_trials)
