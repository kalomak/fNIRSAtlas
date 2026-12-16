"""Shin et al. 2017 ternary mental-task fNIRS dataset."""

from pathlib import Path

import numpy as np
from moabb.datasets import download as dl
from moabb.datasets.metadata.schema import (
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParticipantMetadata,
)

from fnirsatlas.datasets.base import BaseFNIRSDataset
from fnirsatlas.datasets.metadata import FnirsAcquisitionMetadata
from fnirsatlas.datasets.utils import extract_archive

# Wavelengths and sampling interval are given in the released file description.
WAVELENGTHS = (780, 850)
SFREQ = 1 / 0.12288
URL = "https://ndownloader.figshare.com/files/9755482"
CODE = "Shin2017FnirsTernary"
DOI = "10.1038/s41598-017-16639-0"
PARADIGM = "fnirsMentalArithmetic"
SUBJECTS = list(range(1, 16))
# Marker codes are undocumented. Their grand-average HbO at 15 s matches the mental
# arithmetic, word chain and baseline maps in Figs. 4-6 of the paper, in this order.
# Marker 4 starts the initial rest and is not used.
EVENTS = {"mental_arithmetic": 1, "word_chain": 2, "baseline": 3}
# Onsets are at least 38.2 s apart.
INTERVAL = [-2, 15]
N_PAIRS = 204
N_HEADER_LINES = 8
N_RUNS = 3
TRIALS_PER_CLASS = 10 * N_RUNS
MONTAGE_PATH = Path(__file__).parent / "montages" / "shin2017_montage_3d.json"


class Shin2017FnirsTernary(BaseFNIRSDataset):
    """Shin et al. 2017 ternary mental-task dataset.

    Mental arithmetic, word chain or relaxing (baseline) for 10 s after a 2 s
    instruction, with high-density multi-distance prefrontal fNIRS [1]_.

    References
    ----------
    .. [1] Shin, J., Kwon, J., Choi, J., & Im, C.-H. (2017). Performance
           enhancement of a brain-computer interface using high-density
           multi-distance NIRS. Scientific Reports, 7, 16545.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 2 * N_PAIRS},
            hardware="OBELAB NIRSIT",
            # Recorded at Hanyang University, Seoul.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[float(wavelength) for wavelength in WAVELENGTHS],
            n_sources=24,
            n_detectors=32,
            # 15 mm pairs.
            n_short_channels=52,
            # montage-toolkit positions, constructed from the 15 mm grid in Fig. 1 of the
            # paper, with the center of the bottom row at Fpz as in another NIRSIT study
            # (doi:10.3389/fpsyt.2020.564618). At 60 centers shared by two crossing
            # pairs the lower CH number is assumed to be the pair with the lower
            # source number (21.2, 33.5 mm) or the horizontal pair (30 mm).
            sensor_positions="3d",
            # Accelerometer and gyroscope columns of the CSV files.
            other_modalities=["accelerometer", "gyroscope"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": 6, "female": 9},
            age_mean=22.5,
            age_std=2.1,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="mental arithmetic, word chain and baseline",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=10.0,
            stimulus_type="visual task cue and beep",
            stimulus_modalities=["visual", "auditory"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Jaeyoung Shin",
                "Jinuk Kwon",
                "Jongkwan Choi",
                "Chang-Hwan Im",
            ],
            institution="Hanyang University",
            country="KR",
            repository="figshare",
            data_url="https://doi.org/10.6084/m9.figshare.5606029.v1",
            license="CC BY 4.0",
            publication_year=2017,
        ),
        data_structure=DataStructureMetadata(
            n_trials=TRIALS_PER_CLASS * len(EVENTS),
            n_trials_per_class={label: TRIALS_PER_CLASS for label in EVENTS},
            trials_context="per subject",
        ),
        sessions_per_subject=1,
        runs_per_session=N_RUNS,
        file_format="CSV",
    )

    # The 15 mm pairs are at the default threshold, the next separation is 21.2 mm.
    preprocessing_options = {"short_channel_threshold": 0.02}  # noqa: RUF012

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
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        return str(self._download_data(path, force_update, verbose))

    def _get_single_subject_data(self, subject):
        subject_dir = (
            Path(self.data_path(subject)) / "NIRS_figshare" / f"data {subject:03d}"
        )
        # Subject 14 also has derived per-task averages (NIRS_TASK*.csv).
        sources = sorted(subject_dir.glob("NIRS-*_Raw.csv"))
        if len(sources) != N_RUNS:
            raise FileNotFoundError(f"Expected {N_RUNS} runs in {subject_dir}")
        sessions = {}
        for run, source in enumerate(sources):
            self._add_run(sessions, "0fnirs", self._read_raw(source), str(run))
        return sessions

    def _read_raw(self, source):
        # Skip the recording name, blank lines and two column header rows.
        # The last columns, battery and IMU, are not read.
        values = np.genfromtxt(
            source,
            delimiter=",",
            skip_header=N_HEADER_LINES,
            usecols=range(2 + 2 * N_PAIRS),
        )
        # The first sample of each recording is all zeros.
        values = values[1:]
        if np.any(np.isnan(values)):
            raise ValueError(f"Non-numeric values in {source}")

        # Columns are Time, Marker, then 780 and 850 nm of CH1...CH204.
        montage, channel_map = self._load_montage_from_json(MONTAGE_PATH)
        names = [
            f"{channel_map[f'CH{channel}']} {wavelength}"
            for channel in range(1, N_PAIRS + 1)
            for wavelength in WAVELENGTHS
        ]
        # Markers are task onsets: head motion rises 10 s after each marker, when the
        # STOP sign appears.
        marker = values[:, 1].astype(int)
        samples = np.flatnonzero(np.isin(marker, list(EVENTS.values())))
        stim = self._make_stim_raw(len(values), SFREQ, samples, marker[samples])
        raw = self._make_raw(
            np.vstack([values[:, 2:].T, stim.get_data()]),
            [*names, "Stim"],
            ["fnirs_cw_amplitude"] * len(names) + ["stim"],
            SFREQ,
        )
        # The montage needs the wavelengths set by the metadata step.
        self._populate_fnirs_metadata(raw)
        raw.set_montage(montage)
        return self._standardize_raw(raw)

    @staticmethod
    def _download_data(path, force_update, verbose):
        base = Path(dl.get_dataset_path(CODE, path)) / f"MNE-{CODE.lower()}-data"
        marker = base / ".extracted"
        if marker.is_file() and not force_update:
            return base
        archive = Path(dl.data_dl(URL, CODE, path, force_update, verbose))
        base.mkdir(parents=True, exist_ok=True)
        extract_archive(archive, base)
        marker.touch()
        return base
