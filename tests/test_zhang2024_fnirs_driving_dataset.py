"""Tests for the Zhang2024FnirsDriving dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.zhang2024_fnirs_driving import Zhang2024FnirsDriving

SUBJECTS = list(range(1, 21))
SUB1_TASK1_SCENARIOS = [
    "pedestrian_cross_from_left",
    "pedestrian_stand_right",
    "lead_cut_out_right",
    "lead_brake_long",
    "cut_in_right_long",
    "lead_cut_out_left",
    "right_lane_no_cut_in",
    "pedestrian_cross_from_right",
    "pedestrian_cross_from_right",
    "cut_in_right_short",
    "left_lane_no_cut_in",
]
SFREQ = 50.0
N_PAIRS = 8
# 12 segments minus those removed from or truncated in the source release.
RUNS_PER_SUBJECT = {
    1: 10,
    2: 10,
    3: 11,
    4: 11,
    5: 8,
    6: 7,
    7: 10,
    8: 11,
    9: 10,
    10: 9,
    11: 10,
    12: 11,
    13: 9,
    15: 10,
    16: 11,
    18: 9,
    19: 8,
    20: 8,
}


@pytest.fixture(scope="module")
def raw():
    return Zhang2024FnirsDriving().get_data(subjects=[1])[1]["0"]["01"]


@pytest.mark.data
@pytest.mark.manual
class TestRealSubjectData:
    def test_structure(self):
        data = Zhang2024FnirsDriving().get_data(subjects=[20])
        assert set(data) == {20}
        assert set(data[20]) == {"0"}
        assert set(data[20]["0"]) == {"01", "04", "05", "06", "09", "10", "11", "12"}

    def test_sfreq(self, raw):
        assert raw.info["sfreq"] == pytest.approx(SFREQ)

    def test_stim_channel(self, raw):
        stim = mne.pick_types(raw.info, stim=True)
        assert len(stim) == 1
        assert raw.ch_names[stim[0]] == "Stim"

    def test_wavelength_pairs(self, raw):
        names = raw.copy().pick("fnirs_cw_amplitude").ch_names
        names_757 = {name[:-4] for name in names if name.endswith(" 757")}
        names_844 = {name[:-4] for name in names if name.endswith(" 844")}
        assert len(names) == 2 * N_PAIRS
        assert names_757 == names_844
        assert len(names_757) == N_PAIRS

    def test_optode_distances(self, raw):
        distances = mne.preprocessing.nirs.source_detector_distances(
            raw.info, picks="fnirs"
        )
        np.testing.assert_allclose(distances, 0.035, atol=0.005)

    def test_scenario_annotations(self, raw):
        np.testing.assert_allclose(raw.annotations.onset[[0, -1]], [179.66, 734.98])
        assert list(raw.annotations.description) == SUB1_TASK1_SCENARIOS


@pytest.mark.data
@pytest.mark.manual
class TestAllSubjects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_subject_loads(self, subject):
        dataset = Zhang2024FnirsDriving()
        runs = dataset.get_data(subjects=[subject])[subject]["0"]
        assert len(runs) == RUNS_PER_SUBJECT.get(subject, 12)
        for raw in runs.values():
            data = raw.get_data(picks="fnirs_cw_amplitude")
            assert raw.info["sfreq"] == pytest.approx(SFREQ)
            assert len(raw.ch_names) == 2 * N_PAIRS + 1
            assert np.isfinite(data).all()
            assert np.any(data != 0, axis=1).all()
            assert len(raw.annotations) > 0
            assert set(raw.annotations.description) <= set(dataset.event_id)
