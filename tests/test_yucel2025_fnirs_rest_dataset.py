"""Tests for the Yucel2025FnirsRest dataset."""

import pytest

from fnirsatlas.datasets.yucel2025_fnirs import (
    Yucel2025FnirsRest,
    Yucel2025FnirsSqueezing,
)

DEVICES = [("RH",), ("LH",), ("LH", "RH")]


@pytest.mark.data
@pytest.mark.manual
@pytest.mark.parametrize("devices", DEVICES)
@pytest.mark.parametrize("subject", Yucel2025FnirsSqueezing().subject_list)
def test_all_subjects_load(subject, devices):
    runs = Yucel2025FnirsRest(devices=devices).get_data(subjects=[subject])[subject][
        "0"
    ]
    # The sub-236 run 2 recordings have no events, so the devices cannot be aligned.
    skipped = subject == 236 and len(devices) == 2
    assert set(runs) == ({"1"} if skipped else {"1", "2"})
    for raw in runs.values():
        assert len(raw.ch_names) == 52 * len(devices) + 1
        assert set(raw.annotations.description) <= {"rest"}
