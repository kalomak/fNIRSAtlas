"""Tests for the Ning2024FnirsAttention dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.ning2024_fnirs_attention import Ning2024FnirsAttention

SUBJECTS = [8, 12, 13, 14, 15, 16, 19, 21, 22, 23, 24, 25]
EVENTS = {"left": 1, "right": 2, "center": 3}
SFREQ = 50.0
N_PAIRS = 36
SUB08_EVENT_COUNTS = {"01": 13, "02": 33, "03": 44}


@pytest.fixture(scope="module")
def raw():
    return Ning2024FnirsAttention().get_data(subjects=[12])[12]["0"]["01"]


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    def test_structure(self):
        data = Ning2024FnirsAttention().get_data(subjects=[8])
        assert set(data) == {8}
        assert set(data[8]) == {"0"}
        assert set(data[8]["0"]) == {"01", "02", "03"}

    def test_sfreq(self, raw):
        assert raw.info["sfreq"] == pytest.approx(SFREQ)

    def test_stim_channel(self, raw):
        stim = mne.pick_types(raw.info, stim=True)
        assert len(stim) == 1
        assert raw.ch_names[stim[0]] == "Stim"

    def test_wavelength_pairs(self, raw):
        names = raw.copy().pick("fnirs_cw_amplitude").ch_names
        names_690 = {name[:-4] for name in names if name.endswith(" 690")}
        names_830 = {name[:-4] for name in names if name.endswith(" 830")}
        assert len(names) == 2 * N_PAIRS
        assert names_690 == names_830
        assert len(names_690) == N_PAIRS

    def test_subject_8_uses_standard_layout(self, raw):
        runs = Ning2024FnirsAttention().get_data(subjects=[8])[8]["0"]
        for sub08 in runs.values():
            assert sub08.ch_names == raw.ch_names
            np.testing.assert_allclose(
                [ch["loc"][:9] for ch in sub08.info["chs"]],
                [ch["loc"][:9] for ch in raw.info["chs"]],
            )

    def test_short_channels(self, raw):
        distances = mne.preprocessing.nirs.source_detector_distances(
            raw.info, picks="fnirs"
        )
        assert np.sum(distances < 0.015) == 2 * 6

    def test_events(self, raw):
        stim = raw.get_data(picks="Stim").ravel()
        labels = stim[stim > 0].astype(int)
        assert set(raw.annotations.description) == set(EVENTS)
        assert dict(zip(*np.unique(labels, return_counts=True))) == {
            1: 30,
            2: 30,
            3: 30,
        }


@pytest.mark.data
@pytest.mark.manual
class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        runs = Ning2024FnirsAttention().get_data(subjects=[subject])[subject]["0"]
        for run, raw in runs.items():
            data = raw.get_data(picks="fnirs_cw_amplitude")
            assert raw.info["sfreq"] == pytest.approx(SFREQ)
            assert len(raw.ch_names) == 2 * N_PAIRS + 1
            assert np.isfinite(data).all()
            assert np.any(data != 0, axis=1).all()
            assert set(raw.annotations.description) == set(EVENTS)
            if subject == 8:
                expected = SUB08_EVENT_COUNTS[run]
            else:
                # Subject 15's first event lacks a full pre-stimulus interval.
                expected = 89 if subject == 15 else 90
            assert len(raw.annotations) == expected
