"""Khan2026 individual right-hand finger movement fNIRS dataset."""

import shutil
from pathlib import Path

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

URL = (
    "https://ndownloader.figshare.com/files/59576999?private_link=6298861b1dc6be936d73"
)
CODE = "Khan2026FnirsFinger"
DOI = "10.3389/fnhum.2026.1747655"
PARADIGM = "fnirsMotorExecution"
ARCHIVE_ROOT = "FingerTappingDataset_Published2025"
MONTAGE_PATH = Path(__file__).parent / "montages" / "khan2026_montage_3d.json"
SUBJECTS = list(range(1, 26))
RUN_COUNTS = [2, 6, 2, 5, 3, 3, 2, 3, 3, 3, 3, 2, 3, 3, 1, 3, 3, 2, 2, 3, 3, 3, 1, 3, 2]
EVENTS = {"Thumb": 1, "Index": 2, "Middle": 3, "Ring": 4, "Little": 5}
# Three repetitions per class and run.
TRIALS_PER_RUN = 15
# Subject 25 uses 10.1725 Hz.
SFREQ = 3.90625
# Minimum selected-event onset spacing is 19.968 seconds.
# S19 ends 14.48 seconds after its final event, so those are excluded.
INTERVAL = [-2, 15]


class Khan2026FnirsFinger(BaseFNIRSDataset):
    """Khan2026 individual right-hand finger movement fNIRS dataset.

    Self-paced 10 s tapping blocks of the right thumb, index, middle, ring or
    little finger, cued on a monitor and separated by rest blocks [1]_.

    Notes
    -----
    Rest blocks are not a class. The supplied filtered hemoglobin files are not
    used. Subject 25 was recorded with a NIRSport 2 at 10.1725 Hz with 15 s rest
    blocks.

    References
    ----------
    .. [1] Khan, H., Nazeer, H., & Mirtaheri, P. (2026). Open access individual
           finger movement dataset with fNIRS. Frontiers in Human Neuroscience,
           20, 1747655. https://doi.org/10.3389/fnhum.2026.1747655
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 96},
            # SNIRF metaDataTags Device of subjects 1-24. Subject 25: paper.
            hardware="NIRx NIRScoutX 64x32 (subject 25: NIRx NIRSport 2)",
            # Recorded in Norway.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=[760.0, 850.0],
            n_sources=16,
            n_detectors=16,
            n_short_channels=0,
            # montage-toolkit json from the optode positions and fiducials of the
            # subject 25 SNIRF files, used for all subjects. Subjects 1-24 store
            # the same cap layout in a frame without landmarks.
            sensor_positions="3d",
            other_modalities=[],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": 19, "female": 6},
            handedness={"right": 25},
            # Computed from the ages in Table 2 of the paper.
            age_mean=30.1,
            age_std=3.0,
            age_min=25.0,
            age_max=39.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="finger tapping",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=10.0,
            stimulus_type="visual cue",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=["Haroon Khan", "Hammad Nazeer", "Peyman Mirtaheri"],
            institution="OsloMet - Oslo Metropolitan University",
            country="NO",
            repository="figshare",
            data_url="https://figshare.com/s/6298861b1dc6be936d73?file=59576999",
            # The unlisted figshare record states no license. The article is
            # CC BY 4.0.
            license="unknown",
            publication_year=2026,
        ),
        # Median of 3 runs. Subjects have 1-6 runs, 1035 trials in total.
        data_structure=DataStructureMetadata(
            n_trials=3 * TRIALS_PER_RUN,
            n_trials_per_class={
                label: 3 * TRIALS_PER_RUN // len(EVENTS) for label in EVENTS
            },
            trials_context="per subject",
        ),
        file_format="SNIRF",
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=EVENTS,
            code=CODE,
            interval=INTERVAL,
            paradigm=PARADIGM,
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the directory containing one subject's raw SNIRF runs."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        subject_dir = (
            self._download_data(path, force_update, verbose) / f"S{subject:02d}"
        )
        if not subject_dir.is_dir():
            raise FileNotFoundError(f"Missing Khan2026 data for subject {subject}")
        return subject_dir

    def _get_single_subject_data(self, subject):
        subject_dir = Path(self.data_path(subject))
        runs = {
            f"{run}run": self._load_run(subject_dir / filename, subject)
            for run, filename in enumerate(self._source_runs(subject), start=1)
        }
        return {"0fnirs": runs}

    def _load_run(self, path, subject):
        with h5py.File(path, "r") as source:
            raw = self._read_raw_amplitude(source)
            raw.set_annotations(self._read_task_annotations(source, subject))
        return self._standardize_raw(raw)

    def _read_raw_amplitude(self, source):
        data_group = source["nirs/data1"]
        probe = source["nirs/probe"]
        wavelengths = probe["wavelengths"][:]
        raw_indices = self._raw_measurement_indices(data_group)
        order = np.reshape(raw_indices, (2, -1)).T.ravel()
        metadata = [data_group[f"measurementList{index + 1}"] for index in order]
        montage, channel_map = self._load_montage_from_json(MONTAGE_PATH)
        names = [
            self._channel_name(item, wavelengths, channel_map) for item in metadata
        ]
        times = data_group["time"][:]
        measurements = data_group["dataTimeSeries"][:]
        raw = self._make_raw(
            measurements[:, order].T,
            names,
            ["fnirs_cw_amplitude"] * len(names),
            1 / np.median(np.diff(times)),
        )
        # set_montage needs the wavelengths that metadata population adds.
        self._populate_fnirs_metadata(raw)
        return raw.set_montage(montage)

    @staticmethod
    def _raw_measurement_indices(data_group):
        indices = []
        for index in range(data_group["dataTimeSeries"].shape[1]):
            label = data_group[f"measurementList{index + 1}/dataTypeLabel"][()].item()
            if isinstance(label, bytes):
                label = label.decode()
            if label == "RAW":
                indices.append(index)
        if len(indices) != 96:
            raise ValueError(
                f"Expected 96 raw intensity channels, found {len(indices)}"
            )
        return np.asarray(indices)

    @staticmethod
    def _channel_name(measurement, wavelengths, channel_map):
        source = int(measurement["sourceIndex"][()].item())
        detector = int(measurement["detectorIndex"][()].item())
        wavelength = wavelengths[int(measurement["wavelengthIndex"][()].item()) - 1]
        return f"{channel_map[f'S{source}_D{detector}']} {wavelength:g}"

    @staticmethod
    def _read_task_annotations(source, subject):
        trigger_names = range(1, 6) if subject == 25 else range(3, 8)
        onsets, durations, descriptions = [], [], []
        for event, trigger in zip(EVENTS, trigger_names):
            matches = [
                group
                for group in source["nirs"].values()
                if group.name.split("/")[-1].startswith("stim")
                and Khan2026FnirsFinger._stim_name(group) == str(trigger)
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one stimulus group for trigger {trigger}")
            values = matches[0]["data"][:]
            onsets.extend(values[:, 0])
            durations.extend(values[:, 1])
            descriptions.extend([event] * len(values))
        return mne.Annotations(onsets, durations, descriptions)

    @staticmethod
    def _stim_name(group):
        value = group["name"][()].item()
        return value.decode() if isinstance(value, bytes) else str(value)

    @staticmethod
    def _source_runs(subject):
        filenames = [
            f"S{subject:02d}R{run}_TRIM.snirf"
            for run in range(1, RUN_COUNTS[subject - 1] + 1)
        ]
        if subject == 7:
            filenames[1] = "S07S2_TRIM.snirf"
        return filenames

    def _download_data(self, path, force_update, verbose):
        data_dir = Path(dl.get_dataset_path(CODE, path))
        base_dir = data_dir / f"MNE-{CODE.lower()}-data"
        root = base_dir / ARCHIVE_ROOT
        marker = base_dir / ".extracted"
        if marker.is_file() and not force_update:
            return root
        archive_path = Path(dl.data_dl(URL, CODE, path, force_update, verbose))
        marker.unlink(missing_ok=True)
        if root.is_dir():
            shutil.rmtree(root)
        extract_archive(archive_path, base_dir)
        self._validate_extraction(root)
        marker.touch()
        return root

    @classmethod
    def _validate_extraction(cls, root):
        missing = [
            root / f"S{subject:02d}" / filename
            for subject in SUBJECTS
            for filename in cls._source_runs(subject)
            if not (root / f"S{subject:02d}" / filename).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Khan2026 archive is missing {missing[0]}")
