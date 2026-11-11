"""HEFMI-ICH hand motor-imagery fNIRS dataset."""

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
from .utils import homer_nirs_intensity

CODE = "Hefmi2025FnirsMI"
MONTAGE_PATH = Path(__file__).parent / "montages" / "hefmi_ich_montage_3d.json"
BASE_URL = "https://ndownloader.figshare.com/files"
SUBJECTS = list(range(1, 38))
EVENTS = {"Imagery/Left": 1, "Imagery/Right": 2}
# Selected cue onsets are about 24.4 s apart.
INTERVAL = [-2, 15]
DOI = "10.1038/s41597-025-06100-7"
DATA_DOI = "10.6084/m9.figshare.28955456.v4"
SFREQ = 11.0
WAVELENGTHS = (730, 808, 850)
N_PAIRS = 90
FILE_IDS = (
    (54451142, 54451166),
    (54450278, 54450296, 54450290),
    (54450350, 54450353, 54450368),
    (54450359, 54450935, 54450959),
    (54450320, 54450926, 54450944),
    (54451025, 54451079, 54451097),
    (54450917, 54450938, 54450962),
    (54450281, 54450275, 54450269),
    (54450947, 54450932, 54450983),
    (54451103, 54451106, 54451115),
    (54450407, 54450416, 54450422),
    (54451064, 54451067, 54451076),
    (54450398, 54450386, 54450389),
    (54451034, 54451037, 54451184),
    (54450374, 54450371, 54450392),
    (54451001, 54451010, 54451019),
    (54450992, 54450986, 54451004),
    (54450626, 54450653, 54450650),
    (54450569, 54450578, 54450596),
    (54450545, 54450590, 54450533),
    (54450521, 54450458, 54450527),
    (54450044, 54450041, 54450038),
    (54450497, 54450500),
    (54450020, 54450023),
    (54451355,),
    (54450449, 54450452, 54450455),
    (54451367, 54450677, 54450692),
    (54451370, 54450674),
    (54450632, 54450671, 54450668),
    (54450656, 54451364, 54450665),
    (54450575, 54450584, 54450602),
    (54450641, 54450662),
    (54450635, 54450647),
    (54450629, 54450617),
    (54450623, 54450614),
    (54450611, 54450638),
    (54450599, 54450608),
)


class Hefmi2025FnirsMI(BaseFNIRSDataset):
    """HEFMI-ICH hand motor imagery dataset of healthy controls and ICH patients.

    Kinesthetic left- or right-hand grasping imagery for 10 s after a 2 s arrow
    cue, followed by 15 s rest [1]_.

    Notes
    -----
    Subjects 1-17 are healthy controls and subjects 18-37 patients with
    intracerebral hemorrhage (ICH). Subjects have 1-3 runs. EEG, eyes-open
    and eyes-closed baselines, rest onsets, HCX files and processed MAT files
    are not loaded. Source triggers 9 and 11 are the left and right cues, 10
    and 12 their rest onsets.

    References
    ----------
    .. [1] Shi, J., Chen, D., Zhao, X., et al. (2025). HEFMI-ICH: a hybrid
           EEG-fNIRS motor imagery dataset for brain-computer interface in
           intracerebral hemorrhage. Scientific Data, 12, 1816.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": N_PAIRS * len(WAVELENGTHS)},
            hardware="Huichuang NirScan",
            # Recorded in Wuhan, China.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=[float(wavelength) for wavelength in WAVELENGTHS],
            n_sources=32,
            n_detectors=30,
            # All pairs are nominally separated by 3 cm.
            n_short_channels=0,
            # montage-toolkit positions from the paper's MNI optode coordinates
            # (Tables 4 and 5). The .nirs files hold a 2D layout only.
            sensor_positions="3d",
            other_modalities=["EEG"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            health_status="mixed",
            clinical_population="intracerebral hemorrhage",
            gender={"male": 29, "female": 8},
            handedness={"right": 37},
        ),
        experiment=ExperimentMetadata(
            paradigm="fnirsMotorImagery",
            task_type="hand grasping imagery",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=10.0,
            stimulus_type="directional arrow and beep",
            stimulus_modalities=["visual", "auditory"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Jian Shi",
                "Danyang Chen",
                "Xingwei Zhao",
                "Zhixian Zhao",
                "Shengjie Li",
                "Yeguang Xu",
                "Tao Ding",
                "Zheng Zhu",
                "Peng Zhang",
                "Qing Ye",
                "Yingxin Tang",
                "Ping Zhang",
                "Bo Tao",
                "Zhouping Tang",
            ],
            institution="Huazhong University of Science and Technology",
            country="CN",
            repository="figshare",
            data_url=f"https://doi.org/{DATA_DOI}",
            # The figshare record declares CC BY 4.0 but its description
            # prohibits commercial use.
            license="CC BY 4.0",
            publication_year=2025,
        ),
        # 26 of 37 subjects have three runs of 15 trials per class.
        data_structure=DataStructureMetadata(
            n_trials=90,
            n_trials_per_class={label: 45 for label in EVENTS},
            trials_context="per subject",
        ),
        file_format="Homer NIRS",
        sessions_per_subject=1,
        runs_per_session=3,
        # Within-subject left versus right fNIRSBaseNet, 5-fold cross-validation
        # (Fig. 9, "fNIRSNet").
        performance={
            "accuracy_percent": {"subjects 1-17": 64.18, "subjects 18-37": 68.33}
        },
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=EVENTS,
            code=CODE,
            interval=INTERVAL,
            paradigm="fnirsMotorImagery",
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Download and return all raw NIRS run paths for one subject."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        return [
            dl.data_dl(f"{BASE_URL}/{file_id}", CODE, path, force_update, verbose)
            for file_id in FILE_IDS[subject - 1]
        ]

    def _get_single_subject_data(self, subject):
        sessions = {}
        # Source sessions are consecutive runs of one visit.
        for run, fname in enumerate(self.data_path(subject)):
            source = loadmat(fname, squeeze_me=True, struct_as_record=False)
            self._add_run(sessions, "0fnirs", self._convert_run(source), str(run))
        return sessions

    def _convert_run(self, source):
        data, names = self._channel_data(source)
        if not np.isfinite(data).all() or np.any(data <= 0):
            raise ValueError("Continuous-wave intensity must be finite and positive")
        raw = self._make_raw(data, names, ["fnirs_cw_amplitude"] * len(names), SFREQ)
        self._populate_fnirs_metadata(raw)
        raw.set_montage(self._load_montage_from_json(MONTAGE_PATH)[0])
        samples, labels = self._event_data(source, raw.n_times)
        events = np.column_stack([samples, np.zeros(len(samples), dtype=int), labels])
        event_desc = {value: name for name, value in EVENTS.items()}
        raw.set_annotations(mne.annotations_from_events(events, SFREQ, event_desc))
        return self._standardize_raw(raw)

    @staticmethod
    def _channel_data(source):
        data, names = homer_nirs_intensity(source)
        times = np.asarray(source["t"], dtype=float).ravel()
        if data.shape[0] != N_PAIRS * len(WAVELENGTHS):
            raise ValueError(f"Expected 270 intensity channels, got {data.shape[0]}")
        if times.size != data.shape[1] or not np.allclose(np.diff(times), 1 / SFREQ):
            raise ValueError("Invalid 11 Hz time axis")
        if tuple(np.asarray(source["SD"].Lambda, dtype=int)) != WAVELENGTHS:
            raise ValueError(f"Expected wavelengths {WAVELENGTHS}")
        return data, names

    @staticmethod
    def _event_data(source, n_times):
        stim = np.asarray(source["s"])
        if stim.ndim != 2 or stim.shape[0] != n_times or stim.shape[1] < 11:
            raise ValueError(f"Invalid stimulus array shape {stim.shape}")
        left = np.flatnonzero(stim[:, 8])
        right = np.flatnonzero(stim[:, 10])
        if len(left) != 15 or len(right) != 15:
            raise ValueError(
                f"Expected 15 events per hand, got {len(left)} and {len(right)}"
            )
        samples = np.concatenate([left, right])
        labels = np.concatenate(
            [np.full(15, EVENTS["Imagery/Left"]), np.full(15, EVENTS["Imagery/Right"])]
        )
        order = np.argsort(samples)
        return samples[order], labels[order]
