"""Tests for the Rybar2025Fnirs dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.rybar2025_fnirs import (
    Rybar2025FnirsFrontal,
    Rybar2025FnirsTemporal,
)

EVENTS = {"animal": 1, "tool": 2}
FRONTAL = {"sfreq": 7.8125, "n_fnirs": 28}
TEMPORAL = {"sfreq": 8.928571428571429, "n_fnirs": 22}
MONTAGES = [
    (Rybar2025FnirsFrontal, list(range(1, 7)), FRONTAL),
    (Rybar2025FnirsTemporal, list(range(7, 13)), TEMPORAL),
]


@pytest.fixture(scope="module")
def data():
    return Rybar2025FnirsFrontal().get_data(subjects=[1])


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    @pytest.fixture(scope="class")
    @classmethod
    def raw(cls, data):
        return data[1]["0"]["0"]

    def test_structure(self, data):
        assert set(data) == {1}
        assert set(data[1]) == {"0"}
        assert set(data[1]["0"]) == {"0"}

    def test_recording_properties(self, raw):
        assert raw.info["sfreq"] == pytest.approx(FRONTAL["sfreq"])
        fnirs = mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")
        assert len(fnirs) == FRONTAL["n_fnirs"]
        stim = mne.pick_types(raw.info, stim=True)
        assert len(stim) == 1
        assert raw.ch_names[stim[0]] == "Stim"

    def test_wavelength_pairs(self, raw):
        names = raw.copy().pick("fnirs_cw_amplitude").ch_names
        pairs_785 = {name[:-4] for name in names if name.endswith(" 785")}
        pairs_830 = {name[:-4] for name in names if name.endswith(" 830")}
        assert len(pairs_785) == 14
        assert pairs_785 == pairs_830

    def test_signal_is_finite_and_nonzero(self, raw):
        data = raw.get_data(picks="fnirs_cw_amplitude")
        assert np.isfinite(data).all()
        assert np.any(data != 0, axis=1).all()

    def test_events(self, raw):
        stim = raw.get_data(picks="Stim").ravel()
        labels = stim[stim > 0].astype(int)
        assert set(raw.annotations.description) == set(EVENTS)
        assert dict(zip(*np.unique(labels, return_counts=True))) == {1: 90, 2: 90}


@pytest.mark.data
@pytest.mark.manual
class TestAllSubjects:
    @pytest.mark.parametrize(
        ("dataset_class", "montage", "subject"),
        [(cls, montage, s) for cls, subjects, montage in MONTAGES for s in subjects],
    )
    def test_subject_loads(self, dataset_class, montage, subject):
        raw = dataset_class().get_data(subjects=[subject])[subject]["0"]["0"]
        data = raw.get_data(picks="fnirs_cw_amplitude")
        stim = raw.get_data(picks="Stim").ravel()
        labels = stim[stim > 0].astype(int)
        assert raw.info["sfreq"] == pytest.approx(montage["sfreq"])
        assert len(raw.ch_names) == montage["n_fnirs"] + 1
        assert np.isfinite(data).all()
        assert np.any(data != 0, axis=1).all()
        assert dict(zip(*np.unique(labels, return_counts=True))) == {1: 90, 2: 90}
