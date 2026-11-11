"""Tests for the Ajra2026 fNIRS dataset."""

import mne
import pytest

from fnirsatlas.datasets.ajra2026_fnirs_multitask import (
    RUNS,
    SESSIONS_BY_SUBJECT,
    Ajra2026FnirsMultitask,
)

EVENTS = {
    "mental_arithmetic": 1,
    "nback_non_target": 2,
    "2-back": 3,
    "right_motor_imagery": 4,
    "passive_right_arm": 5,
    "right_arm": 6,
    "nback_arithmetic_non_target": 7,
    "nback_arithmetic": 8,
    "nback_arithmetic_right_arm_non_target": 9,
    "nback_arithmetic_right_arm": 10,
}
EXPECTED_EVENTS_BY_TASK = {
    "activemotor": {"right_arm"},
    "full": {
        "nback_arithmetic_right_arm_non_target",
        "nback_arithmetic_right_arm",
    },
    "mentalarithmetic": {"mental_arithmetic"},
    "motorimagery": {"right_motor_imagery"},
    "nback": {"nback_non_target", "2-back"},
    "nbackarithmetic": {
        "nback_arithmetic_non_target",
        "nback_arithmetic",
    },
    "passivemotor": {"passive_right_arm"},
}


def test_openneuro_paths_include_available_tasks():
    dataset = Ajra2026FnirsMultitask()
    paths = dataset._openneuro_file_paths(1)
    recordings = [path for path in paths if path.endswith("_nirs.snirf")]

    assert len(recordings) == sum(
        len(dataset.tasks_by_session[1][session])
        for session in dataset.tasks_by_session[1]
    )


@pytest.mark.data
@pytest.mark.manual
@pytest.mark.parametrize("subject", SESSIONS_BY_SUBJECT)
def test_all_subject_recordings(subject):
    dataset = Ajra2026FnirsMultitask(subjects=[subject])
    sessions = dataset.get_data()[subject]

    assert set(sessions) == set(SESSIONS_BY_SUBJECT[subject])
    for session, runs in sessions.items():
        tasks = dataset.tasks_by_session[subject][session]
        assert set(runs) == {RUNS[task] for task in tasks}
        for task in tasks:
            raw = runs[RUNS[task]]
            events = mne.find_events(raw, stim_channel="Stim", verbose=False)
            assert len(events) == len(raw.annotations)
            expected = {EVENTS[name] for name in EXPECTED_EVENTS_BY_TASK[task]}
            assert set(events[:, 2]) == expected
