"""Tests for the Goldbeck2019 resting-state fNIRS dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.goldbeck2019_fnirs_rest import Goldbeck2019FnirsRest

BAD_PAIR_COUNTS = {7: 1, 8: 3, 13: 2, 14: 2, 15: 2, 16: 2, 17: 2, 20: 2, 21: 4, 30: 1}


@pytest.fixture(scope="module")
def raw():
    return Goldbeck2019FnirsRest().get_data(subjects=[1])[1]["0fnirs"]["0"]


@pytest.mark.data
def test_recording(raw):
    assert isinstance(raw, mne.io.BaseRaw)
    assert raw.info["sfreq"] == 10
    assert raw.n_times == 4400
    assert raw.get_channel_types().count("hbo") == 52
    assert raw.get_channel_types().count("hbr") == 52
    assert raw.get_channel_types().count("stim") == 1
    assert raw.ch_names[:4] == [
        "S11_D11 hbo",
        "S11_D11 hbr",
        "S12_D11 hbo",
        "S12_D11 hbr",
    ]
    assert raw.annotations.description.tolist() == ["resting_state"]
    assert raw.annotations.onset.tolist() == [10]
    assert raw.annotations.duration.tolist() == [420]
    assert mne.find_events(raw, verbose=False).tolist() == [[100, 0, 1]]


@pytest.mark.data
def test_montage(raw):
    """All pairs are positioned on the head with the published 30 mm spacing."""
    locs = np.array([ch["loc"] for ch in raw.info["chs"] if ch["ch_name"] != "Stim"])
    assert not np.isnan(locs[:, :9]).any()
    radii = np.linalg.norm(locs[:, :3], axis=1)
    assert np.allclose(radii, 0.1, atol=0.005)
    # The montage fits 52 published channel centers with 33 optodes, so the
    # nominal 30 mm separation is only approached (max fit error 8 mm).
    distances = np.linalg.norm(locs[:, 3:6] - locs[:, 6:9], axis=1)
    assert ((distances > 0.02) & (distances < 0.031)).all()


@pytest.mark.data
def test_events(raw):
    labels = raw.info["description"].removeprefix("Goldbeck2019 channel labels: ")
    assert labels.split(",")[:3] == ["1_PSC", "2_SupG", "3_SupG"]
    assert len(labels.split(",")) == 52


@pytest.mark.data
@pytest.mark.parametrize("subject", range(1, 44))
def test_all_subjects_load(subject):
    raw = Goldbeck2019FnirsRest().get_data(subjects=[subject])[subject]["0fnirs"]["0"]
    bad_pairs = BAD_PAIR_COUNTS.get(subject, 0)
    assert len(raw.info["bads"]) == 2 * bad_pairs
    for kind in ("hbo", "hbr"):
        picks = mne.pick_types(raw.info, meg=False, fnirs=kind, exclude="bads")
        assert len(picks) == 52 - bad_pairs
        assert np.isfinite(raw.get_data(picks=picks)).all()
