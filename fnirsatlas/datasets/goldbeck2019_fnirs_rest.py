"""Goldbeck 2019 posterior resting-state fNIRS dataset."""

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
from .preprocessing import (
    _promote_bad_segments_to_bad_channels,
    mark_bad_segments_by_invalid_values,
)
from .utils import concentration_length_to_molar, extract_archive

DOI = "10.3389/fnhum.2018.00540"
PARADIGM = "fnirsRestingState"
DATA_DOI = "10.17026/DANS-ZYM-VEWK"
URL = (
    "https://lifesciences.datastations.nl/api/access/dataset/:persistentId/"
    f"?persistentId=doi:{DATA_DOI}"
)
CODE = "Goldbeck2019FnirsRest"
SUBJECTS = list(range(1, 44))
EVENTS = {"resting_state": 1}
# Recorded with a Hitachi ETG-4000, which uses 695 and 830 nm.
WAVELENGTHS = (695, 830)
MONTAGE_PATH = Path(__file__).parent / "montages" / "goldbeck2019_montage_3d.json"
SFREQ = 10.0
N_CHANNELS = 52
N_SAMPLES = 4400
# First and last marked samples of the 7-min resting phase.
REST_SAMPLES = (100, 4300)
SOURCE_DETECTOR_DISTANCE_CM = 3.0


class Goldbeck2019FnirsRest(BaseFNIRSDataset):
    """Goldbeck 2019 posterior resting-state fNIRS dataset.

    Seven-minute eyes-closed resting state over parietal and temporal cortex in
    healthy adults with high or regular flourishing and subjective vitality
    [1]_. The ``resting_state`` annotation marks the published 420 s segment.

    Notes
    -----
    Recording-only: one continuous recording per subject, no classes.

    References
    ----------
    .. [1] Goldbeck, F., Haipt, A., Rosenbaum, D., Rohe, T., Fallgatter, A. J.,
           Hautzinger, M., & Ehlis, A.-C. (2019). The Positive Brain - Resting
           State Functional Connectivity in Highly Vital and Flourishing
           Individuals. Frontiers in Human Neuroscience, 12, 540.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"hbo": N_CHANNELS, "hbr": N_CHANNELS},
            hardware="Hitachi ETG-4000",
            # Recorded in Tübingen, Germany.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=[float(w) for w in WAVELENGTHS],
            # 3x11 probe set: 17 sources and 16 detectors.
            n_sources=17,
            n_detectors=16,
            n_short_channels=0,
            # montage-toolkit positions: the published MNI channel centers
            # (KoordsRecoded.txt) projected onto a 100 mm sphere, with optodes
            # fitted at a nominal 30 mm separation. Optode labels follow
            # Supplementary Figure 1.
            sensor_positions="3d",
            other_modalities=[],
        ),
        # From VPdata.tab in the data record. sex is coded 1 for female, which
        # matches the paper's 65% female.
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"female": 28, "male": 15},
            age_mean=29.4,
            age_std=10.4,
            age_min=20.0,
            age_max=62.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="eyes-closed resting state",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=(REST_SAMPLES[1] - REST_SAMPLES[0]) / SFREQ,
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Florens Goldbeck",
                "Alina Haipt",
                "David Rosenbaum",
                "Tim Rohe",
                "Andreas J. Fallgatter",
                "Martin Hautzinger",
                "Ann-Christine Ehlis",
            ],
            institution="University Hospital of Tübingen",
            country="DE",
            repository="DANS",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC0",
            publication_year=2019,
        ),
        data_structure=DataStructureMetadata(
            n_trials=1,
            n_trials_per_class={label: 1 for label in EVENTS},
            trials_context="per subject",
        ),
        # Separate tab-delimited HbO and HbR files per subject.
        file_format="TSV",
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=EVENTS,
            code=CODE,
            interval=None,
            paradigm=PARADIGM,
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the extracted directory containing a subject's CSV files."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        return str(self._download_data(path, force_update, verbose))

    def _get_single_subject_data(self, subject):
        data_dir = Path(self.data_path(subject))
        prefix = data_dir / "fNIRS_rawdata" / f"RS_VP{subject:02d}_Probe_"
        oxy = self._read_csv(Path(f"{prefix}Oxy.csv"), "Probe1(Oxy)")
        deoxy = self._read_csv(Path(f"{prefix}Deoxy.csv"), "Probe1(Deoxy)")
        raw = self._make_recording(oxy, deoxy, data_dir)
        return self._single_run_session(raw)

    @staticmethod
    def _read_csv(path, first_header):
        with path.open() as handle:
            header = handle.readline().rstrip().split("\t")
        expected = [first_header, *[f"CH{i}" for i in range(1, 53)], "Mark"]
        if header != expected:
            raise ValueError(f"Unexpected Goldbeck2019 header in {path}")
        values = np.genfromtxt(path, delimiter="\t", skip_header=1)
        if values.shape != (N_SAMPLES, N_CHANNELS + 2):
            raise ValueError(
                f"Unexpected Goldbeck2019 CSV shape {values.shape}: {path}"
            )
        if not np.array_equal(values[:, 0], np.arange(1, N_SAMPLES + 1)):
            raise ValueError(f"Unexpected sample sequence in {path}")
        return values

    def _make_recording(self, oxy, deoxy, data_dir):
        if not np.array_equal(oxy[:, -1], deoxy[:, -1]):
            raise ValueError("Goldbeck2019 HbO and HbR markers differ")
        marked = tuple(np.flatnonzero(oxy[:, -1]))
        if marked != REST_SAMPLES:
            raise ValueError(f"Unexpected Goldbeck2019 resting markers: {marked}")
        # first col is sample number
        signals = np.stack((oxy[:, 1:-1], deoxy[:, 1:-1]), axis=2)
        # The ETG-4000 exports mM mm, so /10 gives mM cm.
        signals = concentration_length_to_molar(
            signals / 10, SOURCE_DETECTOR_DISTANCE_CM
        )
        montage, channel_map = self._load_montage_from_json(MONTAGE_PATH)
        # The map gives the Supplementary Figure 1 optode pair of each CSV column.
        pairs = [channel_map[f"CH{index}"] for index in range(1, N_CHANNELS + 1)]
        names = [f"{pair} {kind}" for pair in pairs for kind in ("hbo", "hbr")]
        raw = self._make_raw(
            signals.reshape(N_SAMPLES, -1).T,
            names,
            ["hbo", "hbr"] * N_CHANNELS,
            SFREQ,
            montage=montage,
        )
        self._set_channel_labels(raw, data_dir)
        onset, end = (sample / SFREQ for sample in REST_SAMPLES)
        raw.set_annotations(mne.Annotations([onset], [end - onset], list(EVENTS)))
        raw = mark_bad_segments_by_invalid_values(raw)
        # Reject both chromophores when either has missing samples.
        raw = _promote_bad_segments_to_bad_channels(raw)
        raw = self._populate_fnirs_metadata(raw, default_wavelengths=WAVELENGTHS)
        return self._standardize_raw(raw)

    @staticmethod
    def _set_channel_labels(raw, data_dir):
        """Record the published anatomical label of each channel."""
        labels_path = data_dir / "script_matlab" / "Nodlabels.txt"
        labels = labels_path.read_text().splitlines()
        if len(labels) != N_CHANNELS or any(
            not label.startswith(f"{index}_")
            for index, label in enumerate(labels, start=1)
        ):
            raise ValueError("Unexpected Goldbeck2019 channel labels")
        raw.info["description"] = "Goldbeck2019 channel labels: " + ",".join(labels)

    @staticmethod
    def _download_data(path, force_update, verbose):
        base = Path(dl.get_dataset_path(CODE, path)) / f"MNE-{CODE.lower()}-data"
        marker = base / ".extracted"
        if marker.is_file() and not force_update:
            return base
        archive = Path(dl.data_dl(URL, CODE, path, force_update, verbose))
        base.mkdir(parents=True, exist_ok=True)
        extract_archive(archive, base)
        if len(list((base / "fNIRS_rawdata").glob("*.csv"))) != 86:
            raise RuntimeError(
                "Goldbeck2019 extraction did not produce all 86 CSV files"
            )
        marker.touch()
        return base
