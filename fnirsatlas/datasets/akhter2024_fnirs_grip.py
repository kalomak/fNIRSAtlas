"""Akhter2024 hand-gripping fNIRS dataset."""

import shutil
from pathlib import Path

import mne
import numpy as np
from moabb.datasets import download as dl
from moabb.datasets.metadata.schema import (
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParticipantMetadata,
)

from .base import BaseFNIRSDataset
from .metadata import FnirsAcquisitionMetadata
from .utils import extract_archive

URL = "https://ndownloader.figshare.com/files/52711946"
CODE = "Akhter2024FnirsGrip"
DOI = "10.3390/s24103040"
# The SNIRF files of subjects 12, 19 and 20 are identical to those of 3, 2 and 15.
SUBJECTS = [subject for subject in range(1, 21) if subject not in (12, 19, 20)]
EVENTS = {"rest": 1, "hand_grip": 2}
# SNIRF time vector. The paper rounds it to 10.1725 Hz.
SFREQ = 10.172526
# Hand-grip and shifted rest onsets are 14.942 s apart.
INTERVAL = [-2, 12.9]
SOURCE_LABELS = {0: "rest", 1: "hand_grip"}


class Akhter2024FnirsGrip(BaseFNIRSDataset):
    """Akhter2024 hand-gripping fNIRS dataset.

    Repeated hand gripping (closing and opening) for 10 s, alternating with
    20 s rest [1]_.

    Notes
    -----
    Subjects 12, 19 and 20 duplicate earlier subjects and are excluded.
    The initial and final 30 s baseline rests are excluded. The supplied
    processed HbO/HbR data are not used. Rest onsets are shifted 5 s into each
    20 s rest block to center the epoch.

    References
    ----------
    .. [1] Akhter, J., Naseer, N., Nazeer, H., Khan, H., & Mirtaheri, P. (2024).
           Enhancing Classification Accuracy with Integrated Contextual Gate
           Network: Deep Learning Approach for Functional Near-Infrared
           Spectroscopy Brain-Computer Interface Application. Sensors, 24(10),
           3040.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 40},
            hardware="NIRx NIRSport2",
            # Recorded at Air University, Islamabad, Pakistan.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=[760.0, 850.0],
            n_sources=8,
            n_detectors=8,
            n_short_channels=0,
            # SNIRF probe positions.
            sensor_positions="3d",
            # SNIRF aux channels accelerometer_1_x/y/z and gyroscope_1_x/y/z.
            other_modalities=["accelerometer", "gyroscope"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": 10, "female": 10},
            handedness={"right": 20},
            # Reported as "a range of 20 +/- 5 years".
            age_mean=20.0,
            age_std=5.0,
        ),
        experiment=ExperimentMetadata(
            paradigm="fnirsMotorExecution",
            task_type="hand gripping",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=10.0,
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Jamila Akhter",
                "Noman Naseer",
                "Hammad Nazeer",
                "Haroon Khan",
                "Peyman Mirtaheri",
            ],
            institution="Air University",
            country="PK",
            repository="figshare",
            data_url="https://doi.org/10.6084/m9.figshare.28518803.v1",
            license="CC BY 4.0",
            publication_year=2024,
        ),
        data_structure=DataStructureMetadata(
            n_trials=20,
            n_trials_per_class={label: 10 for label in EVENTS},
            trials_context="per subject",
        ),
        file_format="SNIRF",
        # Within-subject rest versus hand grip, ICGN on HbO samples, random
        # 80/10/10 train/validation/test split of samples (Table 1).
        performance={"accuracy_percent": 91.23, "accuracy_std": 1.60},
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=EVENTS,
            code=CODE,
            interval=INTERVAL,
            paradigm="fnirsMotorExecution",
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the subject's raw SNIRF path."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        root = self._download_data(path, force_update, verbose)
        return str(
            self._single_file(root / f"Sub_{subject}/unfiltered_unlabelled", "*.snirf")
        )

    def _get_single_subject_data(self, subject):
        snirf_path = Path(self.data_path(subject))
        raw = mne.io.read_raw_snirf(snirf_path, preload=True, verbose=False)
        label_path = snirf_path.parents[1] / "filtered_labelled" / f"oxy{subject}.csv"
        raw.set_annotations(self._read_annotations(label_path, raw.info["sfreq"]))
        return self._single_run_session(self._standardize_raw(raw))

    @staticmethod
    def _read_annotations(path, sfreq):
        labels = np.genfromtxt(path, delimiter=",", usecols=(20,), invalid_raise=False)
        labels = labels[np.isfinite(labels)].astype(int)
        transitions = np.flatnonzero(np.diff(labels, prepend=labels[0]))
        selected = labels[transitions]
        if len(transitions) != 20 or set(selected) != set(SOURCE_LABELS):
            raise ValueError(f"Expected 20 alternating rest/grip events in {path}")
        onsets = transitions / sfreq
        # Center the selected 15 s epoch within each 20 s rest block.
        onsets[selected == 0] += 5
        descriptions = [SOURCE_LABELS[label] for label in selected]
        return mne.Annotations(onsets, [10.0] * len(onsets), descriptions)

    def _download_data(self, path, force_update, verbose):
        cache = Path(dl.get_dataset_path(CODE, path)) / f"MNE-{CODE.lower()}-data"
        extracted = cache / "extracted"
        root = extracted / "Nirsfiles"
        marker = root / "Sub_20/filtered_labelled/oxy20.csv"
        if marker.is_file() and not force_update:
            return root
        archive = Path(dl.data_dl(URL, CODE, path, force_update, verbose))
        if extracted.is_dir():
            shutil.rmtree(extracted)
        extract_archive(archive, extracted)
        if not marker.is_file():
            raise FileNotFoundError(f"Archive does not contain {marker}")
        return root

    @staticmethod
    def _single_file(directory, pattern):
        matches = list(directory.glob(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one {pattern} file in {directory}")
        return matches[0]
