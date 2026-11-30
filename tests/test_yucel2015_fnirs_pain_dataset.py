"""Tests for the Yucel2015FnirsPain dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.yucel2015_fnirs_pain import (
    EVENTS,
    SUBJECTS,
    Yucel2015FnirsPain,
)

SESSIONS = ["1ElectricalRun01", "2FingerTappingRun01", "3ImageryRun01", "4ThermalRun01"]
# Recordings per subject. The others have 4.
N_RECORDINGS = {366: 5, 376: 6, 380: 2}


@pytest.fixture(scope="module")
def real_sessions():
    # Two event files of subject 378 name every trial "1".
    return Yucel2015FnirsPain().get_data(subjects=[378])[378]


@pytest.mark.data
class TestRealSubjectData:
    def test_structure(self, real_sessions):
        assert list(real_sessions) == SESSIONS
        assert all(list(runs) == ["01"] for runs in real_sessions.values())

    def test_recording_properties(self, real_sessions):
        raw = real_sessions["1ElectricalRun01"]["01"]
        assert isinstance(raw, mne.io.BaseRaw)
        assert raw.info["sfreq"] == pytest.approx(50.0)
        assert len(mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")) == 102
        assert raw.get_channel_types().count("stim") == 1
        assert raw.ch_names[:3] == ["S1_D1 690", "S1_D1 830", "S1_D17 690"]
        # The montage replaces the 2D SNIRF layout.
        locs = np.array([ch["loc"][:3] for ch in raw.info["chs"][:102]])
        assert np.ptp(locs[:, 2]) > 0.01

    def test_events(self, real_sessions):
        labels = {
            session: runs["01"].annotations.description.tolist()
            for session, runs in real_sessions.items()
        }
        assert set(labels["1ElectricalRun01"]) == {"ElectricalVAS3", "ElectricalVAS7"}
        assert len(labels["1ElectricalRun01"]) == 24
        assert labels["2FingerTappingRun01"] == ["FingerTapping"] * 12
        assert labels["3ImageryRun01"] == ["MotorImagery"] * 12
        assert labels["4ThermalRun01"] == ["ThermalVAS3"] * 5
        for session, runs in real_sessions.items():
            stim = runs["01"].get_data(picks="Stim").ravel()
            assert stim[stim > 0].astype(int).tolist() == [
                EVENTS[label] for label in labels[session]
            ]


@pytest.mark.data
@pytest.mark.parametrize("subject", SUBJECTS)
def test_all_subjects_load(subject):
    sessions = Yucel2015FnirsPain().get_data(subjects=[subject])[subject]
    assert len(sessions) == N_RECORDINGS.get(subject, 4)
    for runs in sessions.values():
        for raw in runs.values():
            data = raw.get_data(picks="fnirs_cw_amplitude")
            assert data.shape[0] == 102
            assert np.isfinite(data).all()
            assert len(raw.annotations) > 0
