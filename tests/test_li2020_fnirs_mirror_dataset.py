"""Tests for the Li2020FnirsMirror dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.li2020_fnirs_mirror import (
    EVENTS,
    SUBJECTS,
    Li2020FnirsMirror,
)


@pytest.mark.data
@pytest.mark.manual
@pytest.mark.parametrize("subject", SUBJECTS)
def test_all_released_subject_data(subject):
    runs = Li2020FnirsMirror().get_data(subjects=[subject])[subject]["01"]
    expected_runs = {"1", "2", "3", "4"} if subject == 6110 else {"1", "2", "3"}
    assert set(runs) == expected_runs

    for raw in runs.values():
        assert isinstance(raw, mne.io.BaseRaw)
        assert raw.info["sfreq"] == pytest.approx(25)
        assert len(raw.copy().pick("fnirs_cw_amplitude").ch_names) == 120
        assert len(raw.copy().pick("stim").ch_names) == 1
        event_annotations = raw.annotations[
            np.isin(raw.annotations.description, list(EVENTS))
        ]
        assert set(event_annotations.description) == set(EVENTS)
        assert len(event_annotations) == 35
        picks = mne.pick_types(raw.info, fnirs=True)
        locations = np.array([raw.info["chs"][pick]["loc"][3:9] for pick in picks])
        radii = np.linalg.norm(locations.reshape(-1, 3), axis=1)
        assert np.all((radii > 0.07) & (radii < 0.11))
        # Bilateral bands: sources on both sides of the midline.
        assert locations[:, 0].min() < -0.04 and locations[:, 0].max() > 0.04
        data = raw.get_data(picks="fnirs_cw_amplitude")
        assert np.isfinite(data).all()
        labels = raw.get_data(picks="Stim").ravel()
        labels = labels[labels > 0].astype(int)
        assert dict(zip(*np.unique(labels, return_counts=True), strict=True)) == {
            value: 7 for value in EVENTS.values()
        }
