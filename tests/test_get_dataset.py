"""Tests for getting datasets by name."""

import pytest

import fnirsatlas
from fnirsatlas.paradigms.fnirs import FNIRSClassification


def test_list_datasets_names_exported_datasets():
    names = fnirsatlas.list_datasets()
    assert "Bnci2014FnirsMA" in names
    assert "BaseFNIRSDataset" not in names


def test_get_dataset_returns_named_dataset():
    assert fnirsatlas.get_dataset("Bnci2014FnirsMA").code == "Bnci2014FnirsMA"


def test_get_dataset_unknown_name_lists_datasets():
    with pytest.raises(ValueError, match="Bnci2014FnirsMA"):
        fnirsatlas.get_dataset("bnci")


@pytest.mark.parametrize("name", fnirsatlas.list_datasets())
def test_dataset_constructs(name):
    dataset = fnirsatlas.get_dataset(name)
    assert dataset.code == name

    subjects = dataset.subject_list[:2]
    assert fnirsatlas.get_dataset(name, subjects=subjects).subject_list == subjects

    # Recording-only datasets have no epoch interval and are not classified.
    is_recording_only = dataset.interval is None
    assert FNIRSClassification().is_valid(dataset) != is_recording_only
