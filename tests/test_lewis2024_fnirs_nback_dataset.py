"""Tests for the Lewis2024FnirsNBack and Lewis2024FnirsNBackRest datasets."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.lewis2024_fnirs_nback import (
    SUBJECTS,
    Lewis2024FnirsNBack,
    Lewis2024FnirsNBackRest,
)

pytestmark = pytest.mark.data

SFREQ = 25.0
RUNS = ("0", "1", "2")


@pytest.fixture(scope="module")
def nback_data():
    return Lewis2024FnirsNBack().get_data(subjects=[301])


@pytest.fixture(scope="module")
def rest_data():
    return Lewis2024FnirsNBackRest().get_data(subjects=[301])


def _stim_labels(raw):
    stim = raw.get_data(picks="Stim").ravel()
    return stim[stim > 0].astype(int)


class TestRawProperties:
    @pytest.fixture(scope="class")
    @classmethod
    def raw(cls, nback_data):
        return nback_data[301]["0fnirs"]["0"]

    def test_runs(self, nback_data):
        assert tuple(nback_data[301]["0fnirs"]) == RUNS

    def test_sfreq(self, raw):
        assert raw.info["sfreq"] == pytest.approx(SFREQ)

    def test_cw_amplitude_channels(self, raw):
        fnirs = mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")
        assert len(fnirs) == 42

    def test_stim_channel(self, raw):
        stim = mne.pick_types(raw.info, stim=True)
        assert len(stim) == 1
        assert raw.ch_names[stim[0]] == "Stim"

    def test_channel_name_format(self, raw):
        names_762 = [name for name in raw.ch_names if name.endswith(" 762")]
        assert len(names_762) == 21
        for name in names_762:
            assert f"{name[:-4]} 842" in raw.ch_names

    def test_data_not_all_zeros(self, raw):
        fnirs = mne.pick_types(raw.info, fnirs=True)
        assert not np.allclose(raw.get_data(picks=fnirs), 0)


class TestAnnotations:
    def test_nback_labels_per_run(self, nback_data):
        for run, label in zip(RUNS, (1, 2, 3)):
            labels = _stim_labels(nback_data[301]["0fnirs"][run])
            assert labels.tolist() == [label] * 4

    def test_rest_labels_per_run(self, rest_data):
        for run in RUNS:
            labels = _stim_labels(rest_data[301]["0fnirs"][run])
            # Rest (2) precedes every n-back block (1).
            assert labels.tolist() == [2, 1] * 4

    def test_extra_rest_dropped(self):
        data = Lewis2024FnirsNBackRest().get_data(subjects=[365])
        for raw in data[365]["0fnirs"].values():
            assert _stim_labels(raw).tolist() == [2, 1] * 4


class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        data = Lewis2024FnirsNBack().get_data(subjects=[subject])
        runs = data[subject]["0fnirs"]
        assert tuple(runs) == RUNS
        for raw in runs.values():
            assert isinstance(raw, mne.io.BaseRaw)
            assert len(raw.ch_names) == 43
            assert raw.info["sfreq"] in (SFREQ, 2 * SFREQ)
