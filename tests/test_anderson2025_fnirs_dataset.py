"""Tests for the Anderson2025FnirsSparse and Anderson2025FnirsHD datasets."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.anderson2025_fnirs import (
    Anderson2025FnirsHD,
    Anderson2025FnirsSparse,
)

SUBJECTS = list(range(1, 18))
EVENTS = {"WordCongruent": 1, "WordIncongruent": 2}
# Subjects 1 and 2 have 12 blocks instead of 18 with both arrays.
BLOCKS_PER_CLASS = {1: 6, 2: 6}
# (class, OpenNeuro ID, sfreq, source-detector pairs, max distance in m)
ARRAYS = [
    (Anderson2025FnirsSparse, "ds006459", 24.4140625, 60, 0.034),
    (Anderson2025FnirsHD, "ds006460", 17.438616071428573, 214, 0.038),
]
N_SHORT_PAIRS = 8


@pytest.fixture(scope="module", params=ARRAYS, ids=["sparse", "hd"])
def array(request):
    cls, _, sfreq, n_pairs, max_distance = request.param
    raw = cls().get_data(subjects=[3])[3]["1"]["1"]
    return raw, sfreq, n_pairs, max_distance


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    @pytest.mark.parametrize("cls", [a[0] for a in ARRAYS])
    def test_structure(self, cls):
        data = cls().get_data(subjects=[3])
        assert list(data) == [3]
        assert list(data[3]) == ["1"]
        assert list(data[3]["1"]) == ["1"]
        assert isinstance(data[3]["1"]["1"], mne.io.BaseRaw)

    def test_recording_properties(self, array):
        raw, sfreq, n_pairs, _ = array
        assert raw.info["sfreq"] == pytest.approx(sfreq)
        assert len(mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")) == 2 * n_pairs
        stim = mne.pick_types(raw.info, stim=True)
        assert len(stim) == 1
        assert raw.ch_names[stim[0]] == "Stim"

    def test_wavelength_pairs(self, array):
        raw, _, n_pairs, _ = array
        names = raw.copy().pick("fnirs_cw_amplitude").ch_names
        assert sum(name.endswith(" 760") for name in names) == n_pairs
        assert sum(name.endswith(" 850") for name in names) == n_pairs
        assert {name[:-4] for name in names if name.endswith(" 760")} == {
            name[:-4] for name in names if name.endswith(" 850")
        }

    def test_short_channels(self, array):
        raw, _, _, max_distance = array
        picks = mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")
        distances = mne.preprocessing.nirs.source_detector_distances(
            raw.info, picks=picks
        )
        assert np.sum(distances < 0.01) == 2 * N_SHORT_PAIRS
        assert distances.max() == pytest.approx(max_distance, abs=0.001)

    def test_signal_is_finite_and_nonzero(self, array):
        data = array[0].get_data(picks="fnirs_cw_amplitude")
        assert np.isfinite(data).all()
        assert np.any(data != 0, axis=1).all()

    def test_events(self, array):
        raw = array[0]
        stim = raw.get_data(picks="Stim").ravel()
        labels = stim[stim > 0].astype(int)
        assert set(raw.annotations.description) == set(EVENTS)
        assert dict(zip(*np.unique(labels, return_counts=True))) == {1: 9, 2: 9}


@pytest.mark.data
@pytest.mark.manual
class TestAllSubjects:
    @pytest.mark.parametrize(
        ("cls", "sfreq", "n_pairs"),
        [(a[0], a[2], a[3]) for a in ARRAYS],
        ids=["sparse", "hd"],
    )
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, cls, sfreq, n_pairs, subject):
        raw = cls().get_data(subjects=[subject])[subject]["1"]["1"]
        data = raw.get_data(picks="fnirs_cw_amplitude")
        stim = raw.get_data(picks="Stim").ravel()
        labels = stim[stim > 0].astype(int)
        n_per_class = BLOCKS_PER_CLASS.get(subject, 9)

        assert len(raw.ch_names) == 2 * n_pairs + 1
        assert raw.info["sfreq"] == pytest.approx(sfreq)
        assert np.isfinite(data).all()
        assert np.any(data != 0, axis=1).all()
        assert dict(zip(*np.unique(labels, return_counts=True))) == {
            1: n_per_class,
            2: n_per_class,
        }
