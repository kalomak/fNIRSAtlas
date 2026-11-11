"""Tests for the Yucel2014FnirsMotion dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.yucel2014_fnirs_motion import (
    EVENTS,
    SUBJECTS,
    Yucel2014FnirsMotion,
)

EVENT_COUNTS = {6018: 70, 6019: 70, 6020: 70}


@pytest.fixture(scope="module")
def real_run():
    return Yucel2014FnirsMotion().get_data(subjects=[6016])[6016]["1"]["01"]


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    def test_recording_properties(self, real_run):
        assert isinstance(real_run, mne.io.BaseRaw)
        assert real_run.info["sfreq"] == pytest.approx(50)
        assert len(mne.pick_types(real_run.info, fnirs="fnirs_cw_amplitude")) == 28
        assert real_run.get_channel_types().count("stim") == 1

    def test_signal_and_events(self, real_run):
        data = real_run.get_data(picks="fnirs_cw_amplitude")
        labels = real_run.get_data(picks="Stim").ravel()
        labels = labels[labels > 0].astype(int)
        assert np.isfinite(data).all()
        assert np.any(data != 0, axis=1).all()
        assert set(real_run.annotations.description) == set(EVENTS)
        assert dict(zip(*np.unique(labels, return_counts=True))) == {
            event_id: 5 for event_id in EVENTS.values()
        }


@pytest.mark.data
@pytest.mark.manual
@pytest.mark.parametrize("subject", SUBJECTS)
def test_all_subjects_load(subject):
    sessions = Yucel2014FnirsMotion().get_data(subjects=[subject])[subject]
    assert set(sessions) == {"1"}
    assert set(sessions["1"]) == {"01"}
    raw = sessions["1"]["01"]
    assert raw.info["sfreq"] == pytest.approx(50)
    assert len(raw.annotations) == EVENT_COUNTS.get(subject, 35)
    assert len(mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")) == 28
