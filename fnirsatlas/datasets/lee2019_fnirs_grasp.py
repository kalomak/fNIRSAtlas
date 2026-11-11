"""Lee2019 right-hand closing fNIRS dataset (Figshare)."""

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
from scipy.io import loadmat

from .base import BaseFNIRSDataset
from .metadata import FnirsAcquisitionMetadata
from .utils import concentration_length_to_molar, extract_archive

DOI = "10.3390/app9183845"
DATA_DOI = "10.6084/m9.figshare.7251785.v2"
PARADIGM = "fnirsMotorExecution"
# Shimadzu LABNIRS wavelengths, also stated in the paper.
DEVICE_WAVELENGTHS = (780, 805, 830)
# 780 and 830 nm best separate HbO and HbR.
WAVELENGTHS = (780, 830)
MONTAGE_PATH = Path(__file__).parent / "montages" / "lee2019_montage_3d.json"
URL = "https://ndownloader.figshare.com/files/14530208"
CODE = "Lee2019FnirsGrasp"
SUBJECTS = list(range(1, 8))
EVENTS = {"rest": 1, "hand_closing": 2}
N_CHANNELS = 9
# 120 ms sampling interval.
SFREQ = 1 / 0.12
SOURCE_DETECTOR_DISTANCE_CM = 3.0
TRIAL_DURATION = 15
# Each 50 s trial is ready (5 s), hand closing (15 s) and hand opening (30 s).
# Rest onsets are placed 14 s into hand opening. The rest epoch then starts
# 12 s after hand closing ends, ends 1 s before the next ready cue, and the
# final one fits in the 809.88 s recordings.
REST_OFFSET = 29
# Selected events are 21 s (rest to closing) or 29 s (closing to rest) apart.
INTERVAL = [-2, 15]


class Lee2019FnirsGrasp(BaseFNIRSDataset):
    """Lee2019 right-hand closing fNIRS dataset.

    Right-hand closing versus rest over the left motor cortex in healthy
    adults. Each 50 s trial is a 5 s ready cue, 15 s hand closing and 30 s hand
    opening, after a 60 s initial rest [1]_.

    Notes
    -----
    The source only marks hand-closing onsets. ``rest`` epochs are placed in
    the hand-opening period.

    References
    ----------
    .. [1] Lee, J., Mukae, N., Arata, J., Iihara, K., & Hashizume, M. (2019).
           Comparison of Feature Vector Compositions to Enhance the Performance
           of NIRS-BCI-Triggered Robotic Hand Orthosis for Post-Stroke Motor
           Recovery. Applied Sciences, 9(18), 3845.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"hbo": N_CHANNELS, "hbr": N_CHANNELS},
            hardware="Shimadzu LABNIRS",
            # Recorded at Kyushu University, Fukuoka, western Japan.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[float(w) for w in DEVICE_WAVELENGTHS],
            n_sources=4,
            n_detectors=4,
            n_short_channels=0,
            # montage-toolkit positions, constructed from the paper's Fig. 2
            # (channel sketch and labelled optode photo), the 30 mm
            # source-detector distance and emitter 4 on C3.
            sensor_positions="3d",
            other_modalities=[],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": len(SUBJECTS)},
            handedness={"right": len(SUBJECTS)},
            age_mean=29.9,
            age_std=5.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="hand closing",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=float(TRIAL_DURATION),
            stimulus_type="on-screen instruction",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Jongseung Lee",
                "Nobutaka Mukae",
                "Jumpei Arata",
                "Koji Iihara",
                "Makoto Hashizume",
            ],
            institution="Kyushu University",
            country="JP",
            repository="figshare",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC0",
            publication_year=2019,
        ),
        data_structure=DataStructureMetadata(
            n_trials=30,
            n_trials_per_class={label: 15 for label in EVENTS},
            trials_context="per subject",
        ),
        # HbO, HbR (mM cm) and Tsec per subject, plus shared TaskOnTimes.
        file_format="MATLAB",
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
        """Return the subject's MATLAB recording path."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        root = self._download_data(path, force_update, verbose)
        return root / f"h{subject}_me.mat"

    def _get_single_subject_data(self, subject):
        path = self.data_path(subject)
        raw = self._read_raw(loadmat(path))
        onsets = loadmat(path.parent / "h_TaskOnTimes.mat")["TaskOnTimes"]
        raw.set_annotations(self._task_annotations(onsets.ravel()))
        return self._single_run_session(self._standardize_raw(raw))

    def _read_raw(self, source):
        # Tsec holds the sample times from 0 s. Check it matches the nominal
        # 120 ms interval so TaskOnTimes seconds map onto samples.
        times = source["Tsec"].ravel()
        if times[0] != 0 or not np.allclose(np.diff(times), 1 / SFREQ):
            raise ValueError("Lee2019 Tsec is not a 120 ms grid starting at 0 s")

        # HbO and HbR are (channel, sample) arrays in Shimadzu's mM cm units.
        # Interleave them per channel and convert to M.
        hbo, hbr = source["HbO"], source["HbR"]
        if hbo.shape != (N_CHANNELS, len(times)) or hbr.shape != hbo.shape:
            raise ValueError(f"Unexpected Lee2019 HbO/HbR shapes {hbo.shape}")
        data = np.stack([hbo, hbr], axis=1).reshape(2 * N_CHANNELS, -1)
        data = concentration_length_to_molar(data, SOURCE_DETECTOR_DISTANCE_CM)

        montage, channel_map = self._load_montage_from_json(MONTAGE_PATH)
        # Row k is channel k of the paper's Fig. 2b.
        pairs = [channel_map[str(ch)] for ch in range(1, N_CHANNELS + 1)]
        names = [f"{pair} {kind}" for pair in pairs for kind in ("hbo", "hbr")]
        raw = self._make_raw(
            data, names, ["hbo", "hbr"] * N_CHANNELS, SFREQ, montage=montage
        )
        return self._populate_fnirs_metadata(raw, default_wavelengths=WAVELENGTHS)

    @staticmethod
    def _task_annotations(onsets):
        # TaskOnTimes gives the 15 hand-closing onsets shared by all subjects.
        if len(onsets) != 15:
            raise ValueError(f"Expected 15 Lee2019 task onsets, found {len(onsets)}")
        closing = onsets.astype(float)
        rest = closing + REST_OFFSET
        return mne.Annotations(
            np.concatenate([closing, rest]),
            TRIAL_DURATION,
            ["hand_closing"] * len(closing) + ["rest"] * len(rest),
        )

    def _download_data(self, path, force_update, verbose):
        extract_dir = (
            Path(dl.get_dataset_path(CODE, path)) / f"MNE-{CODE.lower()}-data" / "data"
        )
        marker = extract_dir / ".extracted"
        if marker.is_file() and not force_update:
            return extract_dir
        archive_path = Path(
            dl.data_dl(URL, CODE, path, force_update, verbose, fname="Data Set.zip")
        )
        if extract_dir.is_dir():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True)
        extract_archive(archive_path, extract_dir)
        expected = [f"h{subject}_me.mat" for subject in SUBJECTS]
        missing = [
            name
            for name in [*expected, "h_TaskOnTimes.mat"]
            if not (extract_dir / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Lee2019 archive is missing {missing[0]}")
        marker.touch()
        return extract_dir
