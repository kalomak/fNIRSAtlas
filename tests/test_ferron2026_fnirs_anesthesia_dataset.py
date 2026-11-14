"""Tests for the Ferron2026FnirsAnesthesia dataset."""

import mne
import numpy as np
import pytest

from fnirsatlas.datasets.ferron2026_fnirs_anesthesia import Ferron2026FnirsAnesthesia

SUBJECTS = [2, 3, 4, 7, 8, 9, 10, 11]
# Source-detector pairs of the three montages.
N_PAIRS = {2: 19, 10: 15, 11: 15}
SFREQ = 7.8125


@pytest.fixture(scope="module")
def raw():
    data = Ferron2026FnirsAnesthesia().get_data(subjects=[2])
    assert list(data) == [2]
    assert list(data[2]) == ["01"]
    assert list(data[2]["01"]) == ["0"]
    return data[2]["01"]["0"]


@pytest.mark.data
def test_recording(raw):
    assert isinstance(raw, mne.io.BaseRaw)
    assert raw.info["sfreq"] == pytest.approx(SFREQ)
    assert raw.times[-1] == pytest.approx(2088.832)
    assert raw.get_channel_types().count("fnirs_cw_amplitude") == 38
    assert raw.get_channel_types().count("stim") == 1
    assert raw.ch_names[:2] == ["S1_D1 760", "S1_D1 850"]
    distances = mne.preprocessing.nirs.source_detector_distances(
        raw.info, picks="fnirs"
    )
    assert ((distances > 0.03) & (distances < 0.045)).all()


@pytest.mark.data
def test_events(raw):
    # Markers in recording order, from the SNIRF file.
    assert raw.annotations.description.tolist() == [
        "baseline",
        "start",
        "verbal/soft",
        "verbal/strong",
        "motor",
        "tetanic/1",
        "loc",
        "end",
        "tetanic/2",
        "roc",
    ]
    assert raw.annotations.onset[0] == pytest.approx(60.584)
    assert (raw.annotations.duration == 0).all()
    event_id = Ferron2026FnirsAnesthesia().event_id
    events = mne.find_events(raw, verbose=False)
    assert events[:, 2].tolist() == [
        event_id[label] for label in raw.annotations.description
    ]


@pytest.mark.data
@pytest.mark.parametrize("subject", SUBJECTS)
def test_all_subjects_load(subject):
    sessions = Ferron2026FnirsAnesthesia().get_data(subjects=[subject])[subject]
    assert list(sessions) == (["01", "02"] if subject == 11 else ["01"])
    for session, runs in sessions.items():
        raw = runs["0"]
        picks = mne.pick_types(raw.info, fnirs="fnirs_cw_amplitude", exclude=[])
        assert len(picks) == 2 * N_PAIRS.get(subject, 20)
        assert np.isfinite(raw.get_data(picks=picks)).all()
        # The second recording of subject 11 has no markers.
        assert (len(raw.annotations) == 0) == (session == "02")
