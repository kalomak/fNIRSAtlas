"""Tests for the Luhmann2020 resting-state fNIRS datasets."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.luhmann2020_fnirs import (
    RUNS,
    Luhmann2020FnirsFrontoparietal,
    Luhmann2020FnirsOccipital,
)

SUBJECTS_1 = [33, 34, 36, 37, 38, 39, 40, 41, 43, 44, 46, 47, 49, 51]
SUBJECTS_2 = [86, 91, 92, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104]


def test_run_names():
    assert RUNS == {
        "resting.snirf": "0resting",
        "resting_hrf_20.snirf": "1hrf20",
        "resting_hrf_50.snirf": "2hrf50",
        "resting_hrf_100.snirf": "3hrf100",
    }


@pytest.fixture(
    scope="module", params=[Luhmann2020FnirsOccipital, Luhmann2020FnirsFrontoparietal]
)
def recordings(request):
    dataset = request.param()
    subject = dataset.subject_list[0]
    return dataset, dataset.get_data(subjects=[subject])[subject]["0fnirs"]


@pytest.mark.data
def test_recording_structure_and_channels(recordings):
    dataset, runs = recordings
    expected_fnirs = 68 if isinstance(dataset, Luhmann2020FnirsOccipital) else 112
    expected_aux = 6 if isinstance(dataset, Luhmann2020FnirsOccipital) else 3

    assert set(runs) == set(RUNS.values())
    for raw in runs.values():
        assert raw.info["sfreq"] == pytest.approx(50.0)
        assert (
            len(mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude")) == expected_fnirs
        )
        assert len(mne.pick_types(raw.info, misc=True)) == expected_aux
        assert len(mne.pick_types(raw.info, stim=True)) == 1
        assert not np.allclose(raw.get_data(picks="fnirs_cw_amplitude"), 0)
        assert not np.allclose(raw.get_data(picks="misc"), 0)


@pytest.mark.data
def test_auxiliary_channel_names(recordings):
    dataset, runs = recordings
    expected = {"Accel X", "Accel Y", "Accel Z"}
    if isinstance(dataset, Luhmann2020FnirsOccipital):
        expected |= {"PPG", "Blood Pressure", "Respiration"}

    assert set(runs["0resting"].copy().pick("misc").ch_names) == expected


@pytest.mark.data
def test_synthetic_hrf_events(recordings):
    dataset, runs = recordings
    expected_count = 15 if isinstance(dataset, Luhmann2020FnirsOccipital) else 29

    assert not runs["0resting"].annotations
    assert not runs["0resting"].get_data(picks="Stim").any()
    for run in ("1hrf20", "2hrf50", "3hrf100"):
        raw = runs[run]
        events = mne.find_events(raw, stim_channel="Stim", verbose=False)
        assert len(events) == expected_count
        assert set(events[:, 2]) == {1}
        assert set(raw.annotations.description) == {"Synthetic HRF"}
        assert set(raw.annotations.duration) == {5.0}


@pytest.mark.data
@pytest.mark.manual
@pytest.mark.parametrize(
    ("dataset_class", "subject"),
    [(Luhmann2020FnirsOccipital, subject) for subject in SUBJECTS_1]
    + [(Luhmann2020FnirsFrontoparietal, subject) for subject in SUBJECTS_2],
)
def test_all_subject_recordings(dataset_class, subject):
    runs = dataset_class(subjects=[subject]).get_data()[subject]["0fnirs"]
    assert set(runs) == set(RUNS.values())
    assert all(isinstance(raw, mne.io.BaseRaw) for raw in runs.values())


@pytest.mark.data
@pytest.mark.parametrize(
    ("dataset_class", "subject"),
    [(Luhmann2020FnirsOccipital, subject) for subject in SUBJECTS_1]
    + [(Luhmann2020FnirsFrontoparietal, subject) for subject in SUBJECTS_2],
)
def test_montage(dataset_class, subject):
    runs = dataset_class(subjects=[subject]).get_data()[subject]["0fnirs"]
    for raw in runs.values():
        # MNE's fNIRS montage reader expects only source-detector channel names.
        fnirs = raw.copy().pick("fnirs_cw_amplitude")
        montage = fnirs.get_montage().get_positions()
        assert montage["coord_frame"] == "head"
        points = np.array(list(montage["ch_pos"].values()))
        assert np.isfinite(points).all()
        # Broad adult-head bounds in meters catch unit errors and planar probes.
        radii = np.linalg.norm(points, axis=1)
        assert np.all((0.04 < radii) & (radii < 0.20))
        assert np.ptp(points[:, 2]) > 0.005
        distances = mne.preprocessing.nirs.source_detector_distances(fnirs.info)
        assert np.all((0.001 < distances) & (distances < 0.06))
        # Count source-detector pairs once, rather than once per wavelength.
        _, indices = np.unique(
            [name.split()[0] for name in fnirs.ch_names], return_index=True
        )
        pair_distances = distances[indices]
        expected_long = 26 if dataset_class is Luhmann2020FnirsOccipital else 48
        assert np.count_nonzero(pair_distances < 0.015) == 8
        assert np.count_nonzero(pair_distances >= 0.015) == expected_long
        # Head coordinates place the ears on X and the nasion on positive Y.
        nasion, lpa, rpa = (montage[name] for name in ("nasion", "lpa", "rpa"))
        assert 0.04 < nasion[1] < 0.15
        assert -0.15 < lpa[0] < -0.04
        assert 0.04 < rpa[0] < 0.15
        np.testing.assert_allclose(nasion[[0, 2]], 0, atol=1e-7)
        np.testing.assert_allclose(lpa[1:], 0, atol=1e-7)
        np.testing.assert_allclose(rpa[1:], 0, atol=1e-7)
