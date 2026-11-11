"""Luhmann2020 resting-state datasets with synthetic HRF ground truth."""

import shutil
import warnings
from pathlib import Path
from typing import ClassVar

import h5py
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

DOI = "10.3389/fnins.2020.579353"
PARADIGM = "fnirsRestingState"
EVENTS = {"Synthetic HRF": 1}
SFREQ = 50.0
WAVELENGTHS = [690.0, 830.0]
# Gamma-function HRF with a 6 s time-to-peak. Source annotations mark 5 s from
# each onset, placed randomly 0-3.5 s into each 20 s window.
TRIAL_DURATION = 16.5
RUNS = {
    "resting.snirf": "0resting",
    "resting_hrf_20.snirf": "1hrf20",
    "resting_hrf_50.snirf": "2hrf50",
    "resting_hrf_100.snirf": "3hrf100",
}
# Runs with synthetic HRFs, at 20, 50 and 100 % amplitude.
N_HRF_RUNS = 3
EXPERIMENT = ExperimentMetadata(
    paradigm=PARADIGM,
    task_type="fixation-cross resting state with synthetic HRFs",
    events=EVENTS,
    n_classes=len(EVENTS),
    class_labels=list(EVENTS),
    trial_duration=TRIAL_DURATION,
    mode="offline",
)
DOCUMENTATION = DocumentationMetadata(
    doi=DOI,
    investigators=[
        "Alexander von Lühmann",
        "Xinge Li",
        "Natalie Gilmore",
        "David A. Boas",
        "Meryem A. Yücel",
    ],
    institution="Boston University",
    country="US",
    repository="NITRC",
    data_url="https://www.nitrc.org/frs/?group_id=1453",
    # NITRC project luhmann20synhrf.
    license="BSD",
    publication_year=2020,
)


class _BaseLuhmann2020Fnirs(BaseFNIRSDataset):
    _url: ClassVar[str]
    _archive_root: ClassVar[str]
    _montage_directory: ClassVar[str]
    _subjects: ClassVar[tuple[int, ...]]
    _aux_channels: ClassVar[tuple[tuple[str, str], ...]]

    def __init__(self, subjects=None, sessions=None):
        self._annotation_rename_map = {"1": "Synthetic HRF"}
        super().__init__(
            subjects=list(self._subjects),
            sessions_per_subject=1,
            events=EVENTS,
            code=type(self).__name__,
            interval=None,
            paradigm=PARADIGM,
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    def data_path(
        self,
        subject,
        path=None,
        force_update=False,
        update_path=None,
        verbose=None,
    ):
        """Return the directory containing one subject's four SNIRF files."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        root = self._download_data(path, force_update, verbose)
        return str(root / f"Subj{subject}")

    def _get_single_subject_data(self, subject):
        subject_path = Path(self.data_path(subject))
        montage = self._load_subject_montage(subject)
        sessions = {}
        for filename, run in RUNS.items():
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=RuntimeWarning,
                    message="The data only contains 2D location information.*",
                )
                raw = mne.io.read_raw_snirf(
                    subject_path / filename, preload=True, verbose=False
                )
            raw.set_montage(montage)
            self._add_aux_channels(raw, subject_path / filename)
            self._add_run(sessions, "0fnirs", self._standardize_raw(raw), run)
        return sessions

    def _load_subject_montage(self, subject):
        path = (
            Path(__file__).parent
            / "montages"
            / self._montage_directory
            / f"Subj{subject}.json"
        )
        return self._load_montage_from_json(path)[0]

    def _add_aux_channels(self, raw, path):
        with h5py.File(path, "r") as source:
            nirs = source["nirs"]
            data = []
            for key, name in self._aux_channels:
                aux = nirs[key]
                values = np.asarray(aux["dataTimeSeries"][:]).reshape(-1)
                times = np.asarray(aux["time"][:]).reshape(-1)
                if len(values) != raw.n_times or not np.allclose(times, raw.times):
                    raise ValueError(
                        f"Auxiliary channel {name} is not aligned in {path}"
                    )
                data.append(values)
        aux_raw = self._make_raw(
            data,
            [name for _, name in self._aux_channels],
            ["misc"] * len(data),
            raw.info["sfreq"],
        )
        raw.add_channels([aux_raw], force_update_info=True)

    def _download_data(self, path, force_update, verbose):
        cache = Path(dl.get_dataset_path(self.code, path))
        cache /= f"MNE-{self.code.lower()}-data"
        extracted = cache / "extracted"
        root = extracted / self._archive_root
        marker = extracted / ".complete"
        if marker.is_file() and not force_update:
            return root
        archive_path = Path(
            dl.data_dl(self._url, self.code, path, force_update, verbose)
        )
        if extracted.exists():
            shutil.rmtree(extracted)
        extracted.mkdir(parents=True)
        extract_archive(archive_path, extracted)
        self._validate_extraction(root)
        marker.touch()
        return root

    def _validate_extraction(self, root):
        missing = [
            path
            for subject in self._subjects
            for filename in RUNS
            if not (path := root / f"Subj{subject}" / filename).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Archive does not contain {missing[0]}")


class Luhmann2020FnirsOccipital(_BaseLuhmann2020Fnirs):
    """von Lühmann et al. 2020 occipital resting-state dataset (Dataset I).

    5 min of rest while looking at a fixation cross, recorded once and then
    augmented with synthetic HRFs at 20, 50 and 100 % amplitude [1]_. Each
    subject has the original and the three augmented recordings.

    Notes
    -----
    Undocumented SNIRF aux streams ``aux1`` and ``aux8`` are omitted.

    References
    ----------
    .. [1] von Lühmann, A., Li, X., Gilmore, N., Boas, D. A., & Yücel, M. A.
           (2020). Open Access Multimodal fNIRS Resting State Dataset With and
           Without Synthetic Hemodynamic Responses. Frontiers in Neuroscience,
           14, 579353.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 68},
            hardware="TechEn CW6",
            # Recorded in Boston, USA.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=WAVELENGTHS,
            # SNIRF probe. The paper reports 14 detectors and 2 short-separation
            # channels, but every SNIRF file has 8 8 mm pairs besides the 26 30
            # mm pairs.
            n_sources=8,
            n_detectors=20,
            n_short_channels=8,
            # Measured subject-specific digitizations from the NITRC release,
            # as montage-toolkit json files.
            sensor_positions="3d",
            other_modalities=[
                "accelerometer",
                "PPG",
                "blood pressure",
                "respiration",
                "unlabelled aux",
            ],
        ),
        participants=ParticipantMetadata(
            n_subjects=14,
            gender={"male": 11, "female": 3},
            # Handedness, age range and unrounded age statistics are from the
            # release's Subject_info.xlsx.
            handedness={"right": 10, "left": 4},
            age_mean=21.3,
            age_std=2.3,
            age_min=18.0,
            age_max=27.0,
        ),
        experiment=EXPERIMENT,
        documentation=DOCUMENTATION,
        # 15 HRFs per augmented run for 12 of 14 subjects, 12 and 14 for the
        # others.
        data_structure=DataStructureMetadata(
            n_trials=N_HRF_RUNS * 15,
            n_trials_per_class={"Synthetic HRF": N_HRF_RUNS * 15},
            trials_context="per subject",
        ),
        runs_per_session=len(RUNS),
        file_format="SNIRF",
    )

    _url = "https://www.nitrc.org/frs/downloadlink.php/11884"
    _archive_root = "resting_state_1"
    _montage_directory = "luhmann2020_1"
    _subjects = (33, 34, 36, 37, 38, 39, 40, 41, 43, 44, 46, 47, 49, 51)
    _aux_channels = (
        ("aux2", "Accel X"),
        ("aux3", "Accel Y"),
        ("aux4", "Accel Z"),
        ("aux5", "PPG"),
        ("aux6", "Blood Pressure"),
        ("aux7", "Respiration"),
    )


class Luhmann2020FnirsFrontoparietal(_BaseLuhmann2020Fnirs):
    """von Lühmann et al. 2020 fronto-parietal resting-state dataset (Dataset II).

    10 min of rest while looking at a fixation cross, recorded once and then
    augmented with synthetic HRFs at 20, 50 and 100 % amplitude [1]_. Each
    subject has the original and the three augmented recordings.

    Notes
    -----
    Undocumented SNIRF aux streams ``aux1`` and ``aux5`` to ``aux8`` are
    omitted. Subjects 95 to 102 have no digitization and use Subj103's montage.

    References
    ----------
    .. [1] von Lühmann, A., Li, X., Gilmore, N., Boas, D. A., & Yücel, M. A.
           (2020). Open Access Multimodal fNIRS Resting State Dataset With and
           Without Synthetic Hemodynamic Responses. Frontiers in Neuroscience,
           14, 579353.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 112},
            hardware="TechEn CW6",
            # Recorded in Boston, USA.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=WAVELENGTHS,
            n_sources=16,
            n_detectors=32,
            n_short_channels=8,
            # Measured digitizations from the NITRC release, as montage-toolkit
            # json files.
            sensor_positions="3d",
            other_modalities=["accelerometer", "unlabelled aux"],
        ),
        participants=ParticipantMetadata(
            n_subjects=14,
            # One subject did not report gender.
            gender={"male": 7, "female": 6},
            age_mean=32.0,
            age_std=19.0,
        ),
        experiment=EXPERIMENT,
        documentation=DOCUMENTATION,
        # Median of 29 to 38 HRFs per augmented run in the SNIRF files. The paper
        # reports an average of 38.
        data_structure=DataStructureMetadata(
            n_trials=N_HRF_RUNS * 36,
            n_trials_per_class={"Synthetic HRF": N_HRF_RUNS * 36},
            trials_context="per subject",
        ),
        runs_per_session=len(RUNS),
        file_format="SNIRF",
    )

    _url = "https://www.nitrc.org/frs/downloadlink.php/11885"
    _archive_root = "resting_state_2"
    _montage_directory = "luhmann2020_2"
    _subjects = (86, 91, 92, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104)
    _aux_channels = (
        ("aux2", "Accel X"),
        ("aux3", "Accel Y"),
        ("aux4", "Accel Z"),
    )

    def _load_subject_montage(self, subject):
        # DATASET_II_with3D.zip lacks digitizations for subjects 95–102. Use
        # Subj103 as a template.
        if subject in range(95, 103):
            subject = 103
        return super()._load_subject_montage(subject)
