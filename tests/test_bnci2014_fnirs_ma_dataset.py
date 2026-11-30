"""Tests for Bnci2014FnirsMA dataset."""

import mne
import numpy as np
import pytest
from mne.preprocessing.nirs import source_detector_distances

from fnirsatlas.datasets.bnci2014_fnirs_ma import N_RUNS, SFREQ, Bnci2014FnirsMA

N_HBO = 52
N_HBR = 52
N_CHANNELS = N_HBO + N_HBR + 1  # +1 for stim


@pytest.fixture(scope="module")
def dataset():
    return Bnci2014FnirsMA()


@pytest.fixture(scope="module")
def data(dataset):
    return dataset.get_data(subjects=[1])


@pytest.mark.data
class TestDataStructure:
    def test_returns_dict(self, data):
        assert isinstance(data, dict)

    def test_subject_keys(self, data):
        assert 1 in data

    def test_session_keys(self, data):
        assert list(data[1]) == ["0fnirs"]

    def test_run_keys(self, data):
        assert list(data[1]["0fnirs"]) == [str(run) for run in range(N_RUNS[1])]

    def test_raw_type(self, data):
        raw = data[1]["0fnirs"]["0"]
        assert isinstance(raw, mne.io.RawArray)


@pytest.mark.data
class TestRawProperties:
    @pytest.fixture(scope="class")
    @classmethod
    def raw(cls, data):
        return data[1]["0fnirs"]["0"]

    def test_sfreq(self, raw):
        assert raw.info["sfreq"] == SFREQ

    def test_n_channels(self, raw):
        assert len(raw.ch_names) == N_CHANNELS

    def test_hbo_channels(self, raw):
        hbo = mne.pick_types(raw.info, fnirs="hbo")
        assert len(hbo) == N_HBO

    def test_hbr_channels(self, raw):
        hbr = mne.pick_types(raw.info, fnirs="hbr")
        assert len(hbr) == N_HBR

    def test_stim_channel(self, raw):
        stim = mne.pick_types(raw.info, stim=True)
        assert len(stim) == 1
        assert raw.ch_names[stim[0]] == "Stim"

    def test_channels_follow_figure_numbering(self, raw):
        # Data column k is figure channel k. Channel 48 lies at Fp1.
        for column, name in ((1, "S1_D1"), (11, "S1_D6"), (48, "S15_D14")):
            assert raw.ch_names[2 * column - 2] == f"{name} hbo"
            assert raw.ch_names[2 * column - 1] == f"{name} hbr"

    def test_source_detector_distance(self, raw):
        distances = source_detector_distances(raw.copy().pick("hbo").info)
        assert np.allclose(distances, 0.03, atol=0.002)

    def test_data_not_all_zeros(self, raw):
        data_arr = raw.get_data()
        assert not np.allclose(data_arr[:104], 0)


@pytest.mark.data
class TestAnnotations:
    @pytest.fixture(scope="class")
    @classmethod
    def stim_data(cls, data):
        raw = data[1]["0fnirs"]["0"]
        return raw.get_data(picks="Stim").flatten()

    def test_stim_has_events(self, stim_data):
        assert np.any(stim_data > 0)

    def test_event_labels(self, stim_data):
        unique = set(stim_data[stim_data > 0].astype(int))
        assert unique == {1, 2}

    def test_balanced_events(self, stim_data):
        labels = stim_data[stim_data > 0].astype(int)
        n_ma = np.sum(labels == 1)
        n_bl = np.sum(labels == 2)
        assert n_ma == n_bl


@pytest.mark.data
class TestAllSubjects:
    @pytest.mark.parametrize("subject", range(1, 9))
    def test_subject_loads(self, subject):
        ds = Bnci2014FnirsMA()
        data = ds.get_data(subjects=[subject])
        assert subject in data
        assert len(data[subject]["0fnirs"]) == N_RUNS[subject]

    @pytest.mark.parametrize("subject", range(1, 9))
    def test_run_count_matches(self, subject):
        ds = Bnci2014FnirsMA()
        data = ds.get_data(subjects=[subject])
        for raw in data[subject]["0fnirs"].values():
            assert len(raw.ch_names) == N_CHANNELS
