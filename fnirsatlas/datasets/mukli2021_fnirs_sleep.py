"""Mukli2021 sleep-deprivation finger-tapping fNIRS dataset (PhysioNet)."""

import shutil
import warnings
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
from .utils import extract_archive, nirx_head_model_montage

URL = "https://physionet.org/content/sleep-dep-hemo-cog/get-zip/1.0.0/"
# The URL does not end in a file name.
ARCHIVE_NAME = "sleep-dep-hemo-cog-1.0.0.zip"
CODE = "Mukli2021FnirsSleep"
DOI = "10.1002/brb3.2135"
DATA_DOI = "10.13026/669h-cx11"
SFREQ = 3.90625
ARCHIVE_ROOT = (
    "effect-of-24-hour-sleep-deprivation-on-cerebral-hemodynamics-"
    "and-cognitive-performance-1.0.0"
)
# Source IDs. Subject 2 was excluded by the authors for poor signal quality
# and is absent from the release.
SUBJECTS = [1, *range(3, 11)]
EVENTS = {"Tapping/Left": 1, "Tapping/Right": 2}
# Source trigger codes: left blocks (Stim1, 3, 5) are 1, right (Stim2, 4, 6) 15.
TRIGGER_EVENTS = {1: "Tapping/Left", 15: "Tapping/Right"}
# Source folders per session: rested, then after 24 h of sleep deprivation.
SESSIONS = {"0before": "gr1_before/{:03d}_before", "1after": "gr2_after/{:03d}_after"}
TRIAL_DURATION = 10
# Onsets are at least 24.832 s apart.
INTERVAL = [-2, 22.5]


class Mukli2021FnirsSleep(BaseFNIRSDataset):
    """Mukli et al. 2021 finger tapping dataset before and after sleep deprivation.

    After 1 min of rest, subjects tapped their left or right index finger for
    10 s on an auditory command, three blocks per hand in alternation, once
    rested and once after 24 h of sleep deprivation [1]_ [2]_ [3]_.

    Notes
    -----
    The authors excluded subject 2 for poor signal quality and the release
    omits it. Source subject IDs are kept. The default channel-quality
    preprocessing drops 3 of 18 recordings (subject 3 ``1after``, both subject 5
    sessions) for more than 50% bad channels.

    References
    ----------
    .. [1] Mukli, P., Csipo, T., Lipecz, A., et al. (2021). Sleep deprivation
           alters task-related changes in functional connectivity of the frontal
           cortex: A near-infrared spectroscopy study. Brain and Behavior,
           11(8), e02135.
    .. [2] Csipo, T., Lipecz, A., Owens, C., et al. (2021). Sleep deprivation
           impairs cognitive performance, alters task-associated cerebral blood
           flow and decreases cortical neurovascular coupling-related
           hemodynamic responses. Scientific Reports, 11, 20994.
    .. [3] Mukli, P., Yabluchanskiy, A., & Csipo, T. (2021). Effect of 24-hour
           sleep deprivation on cerebral hemodynamics and cognitive performance
           (version 1.0.0). PhysioNet. https://doi.org/10.13026/669h-cx11
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            # [1] and [3] state 48 channels, but the S-D masks, headers and
            # probe files of all recordings contain 40 pairs.
            channel_types={"fnirs_cw_amplitude": 80},
            # Device line of the NIRx .hdr files.
            hardware="NIRx NIRScoutX 64x32",
            # Recorded in Oklahoma, US.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[760.0, 850.0],
            n_sources=16,
            n_detectors=16,
            n_short_channels=0,
            # NIRx head model template positions from probeInfo.mat, identical
            # for all subjects, 128-port Easycap 10-10 layout.
            sensor_positions="3d",
            # The .hdr files have no analog inputs. CANTAB test scores are in a
            # separate CSV.
            other_modalities=[],
        ),
        # [1] reports the 10 recruited subjects: males, 27.6 +- 3.7 years, one
        # left-handed. The released 9 are male.
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": len(SUBJECTS)},
        ),
        experiment=ExperimentMetadata(
            paradigm="fnirsMotorExecution",
            task_type="finger tapping",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=TRIAL_DURATION,
            stimulus_type="auditory command",
            stimulus_modalities=["auditory"],
            primary_modality="auditory",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=["Peter Mukli", "Andriy Yabluchanskiy", "Tamas Csipo"],
            institution="University of Oklahoma Health Sciences Center",
            country="US",
            repository="PhysioNet",
            data_url=f"https://doi.org/{DATA_DOI}",
            # License of the PhysioNet record page. The LICENSE.txt in the
            # archive is CC BY-NC-SA 4.0.
            license="PhysioNet Contributor Review Health Data License 1.5.0",
            publication_year=2021,
        ),
        # 3 blocks per class in each of the 2 sessions.
        data_structure=DataStructureMetadata(
            n_trials=12,
            n_trials_per_class={label: 6 for label in EVENTS},
            trials_context="per subject",
        ),
        sessions_per_subject=len(SESSIONS),
        file_format="NIRx",
        external_links={"scirep_paper": "https://doi.org/10.1038/s41598-021-00188-8"},
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=len(SESSIONS),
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
        """Return the native NIRx recording directories of one subject."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        root = self._download_data(path, force_update, verbose)
        return [root / folder.format(subject) for folder in SESSIONS.values()]

    def _get_single_subject_data(self, subject):
        paths = self.data_path(subject)
        return {
            session: {"0": self._load_run(path)}
            for session, path in zip(SESSIONS, paths, strict=True)
        }

    def _load_run(self, path):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="A single dat file was expected.*"
            )
            raw = mne.io.read_raw_nirx(path, preload=True, verbose=False)
        # MNE reads the NIRx head model positions as MNI.
        (probe_info,) = Path(path).glob("*probeInfo.mat")
        raw.set_montage(nirx_head_model_montage(probe_info))
        raw.set_annotations(self._read_events(path, raw))
        return self._standardize_raw(raw)

    @staticmethod
    def _read_events(path, raw):
        # MNE only reads the .evt file that shares the .hdr stem, which subject
        # 1's re-exported rested recording ("ed_*.rpt.evt") lacks. Reading every
        # recording's single .evt file here keeps one event source for all.
        # Each .evt row is the trigger sample followed by the 8 trigger input
        # bits, least significant first.
        (evt,) = Path(path).glob("*.evt")
        rows = np.loadtxt(evt, ndmin=2).astype(int)
        codes = rows[:, 1:] @ (2 ** np.arange(rows.shape[1] - 1))
        unknown = set(codes) - TRIGGER_EVENTS.keys()
        if unknown:
            raise ValueError(f"Unknown Mukli2021 trigger codes {unknown}: {evt}")
        return mne.Annotations(
            rows[:, 0] / raw.info["sfreq"],
            TRIAL_DURATION,
            [TRIGGER_EVENTS[code] for code in codes],
            orig_time=raw.annotations.orig_time,
        )

    def _download_data(self, path, force_update, verbose):
        # The archive is cached in the same MNE directory, so extract next to it.
        extract_dir = (
            Path(dl.get_dataset_path(CODE, path)) / f"MNE-{CODE.lower()}-data" / "data"
        )
        root = extract_dir / ARCHIVE_ROOT
        marker = extract_dir / ".extracted"
        if marker.is_file() and not force_update:
            return root
        archive_path = Path(
            dl.data_dl(URL, CODE, path, force_update, verbose, fname=ARCHIVE_NAME)
        )
        if extract_dir.is_dir():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True)
        extract_archive(archive_path, extract_dir)
        missing = [
            folder.format(subject)
            for subject in SUBJECTS
            for folder in SESSIONS.values()
            if not (root / folder.format(subject)).is_dir()
        ]
        if missing:
            raise FileNotFoundError(f"Mukli2021 archive is missing {missing[0]}")
        marker.touch()
        return root
