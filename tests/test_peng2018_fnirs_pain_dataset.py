"""Tests for the Peng2018FnirsPain dataset."""

from io import StringIO

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.peng2018_fnirs_pain import EVENTS, SUBJECTS, Peng2018FnirsPain


def test_event_labels_and_exclusions_are_normalized():
    source = StringIO(
        "onset\tduration\ttrial_type\tvalue\n"
        "30\t5\tElectrical VAS 3\t1\n"
        "60\t5\tElectricalVAS7\t-1\n"
    )
    events = Peng2018FnirsPain()._load_events(source)
    assert events["trial_type"].tolist() == ["ElectricalVAS3", "ElectricalVAS7"]
    assert events["value"].tolist() == [1, 2]
    assert events["excluded"].tolist() == [False, True]


@pytest.fixture(scope="module")
def real_sessions():
    return Peng2018FnirsPain().get_data(subjects=[2])[2]


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    def test_structure(self, real_sessions):
        assert set(real_sessions) == {"1", "2"}
        assert all(
            set(runs) == {"01", "02", "03", "04"} for runs in real_sessions.values()
        )

    def test_recording_properties(self, real_sessions):
        raw = real_sessions["1"]["01"]
        assert isinstance(raw, mne.io.BaseRaw)
        assert raw.info["sfreq"] == 25
        assert len(mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")) == 66
        assert raw.get_channel_types().count("stim") == 1

    def test_events(self, real_sessions):
        dataset = Peng2018FnirsPain()
        for session, runs in real_sessions.items():
            for run, raw in runs.items():
                metadata = dataset.get_additional_metadata(2, session, run)
                labels = raw.get_data(picks="Stim").ravel()
                labels = labels[labels > 0].astype(int)
                assert set(raw.annotations.description) == EVENTS.keys()
                assert len(labels) == len(metadata)
                assert set(labels) == set(EVENTS.values())


@pytest.mark.data
@pytest.mark.manual
@pytest.mark.parametrize("subject", SUBJECTS)
def test_all_subjects_load(subject):
    sessions = Peng2018FnirsPain().get_data(subjects=[subject])[subject]
    assert set(sessions) == {"1", "2"}
    assert all(set(runs) == {"01", "02", "03", "04"} for runs in sessions.values())
    for runs in sessions.values():
        for raw in runs.values():
            data = raw.get_data(picks="fnirs_cw_amplitude")
            assert data.shape[0] == 66
            assert np.isfinite(data).all()
            assert np.any(data != 0, axis=1).all()
