"""Yucel2014 induced-motion fNIRS dataset (OpenNeuro ds005929)."""

from pathlib import Path

import mne
from moabb.datasets.metadata.schema import (
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParticipantMetadata,
)

from .bids_base import BaseBIDSFNIRSDataset, build_bids_fnirs_file_paths
from .metadata import FnirsAcquisitionMetadata
from .openneuro import download_openneuro_dataset_files

MONTAGE_PATH = Path(__file__).parent / "montages" / "yucel2014_montage_3d.json"
OPENNEURO_ID = "ds005929"
DOI = "10.1016/j.neuroimage.2013.06.054"
DATA_DOI = "10.18112/openneuro.ds005929.v1.0.1"
PARADIGM = "fnirsMotorExecution"
SUBJECTS = [6016, 6018, 6019, 6020, 6021, 6022, 6023]
EVENTS = {
    "Read loudly: THERE IS ALWAYS HOPE.": 1,
    "Nod up and down": 2,
    "Nod sideways": 3,
    "Twist body right": 4,
    "Twist body left": 5,
    "Shake head rapidly": 6,
    "Rise your eyebrow": 7,
}
CODE = "Yucel2014FnirsMotion"
TASK = "MA"
SESSION = "1"
SFREQ = 50.0
N_PAIRS = 14
WAVELENGTHS = [690.0, 830.0]
TRIAL_DURATION = 3.0
# Selected events are at least 8 seconds apart in the source data.
INTERVAL = [-2, 6]


class Yucel2014FnirsMotion(BaseBIDSFNIRSDataset):
    """Yucel2014 induced-motion fNIRS dataset.

    Healthy adults read aloud, nodded up and down, nodded sideways, twisted
    right, twisted left, shook the head rapidly and raised the eyebrows, each
    for 3 s, with a Velcro probe over the right and a collodion-fixed probe over
    the left motor region [1]_.

    Notes
    -----
    The paper's resting-state and epilepsy recordings are not in the OpenNeuro
    release. The release has 7 subjects, the paper reports 5. Subjects 6018,
    6019 and 6020 have 10 trials per class instead of 5.

    References
    ----------
    .. [1] Yücel, M. A., Selb, J., Boas, D. A., Cash, S. S., & Cooper, R. J.
           (2014). Reducing motion artifacts for long-term clinical NIRS
           monitoring using collodion-fixed prism-based optical fibers.
           NeuroImage, 85, 192-201.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": len(WAVELENGTHS) * N_PAIRS},
            hardware="TechEn CW6",
            # Recorded at Massachusetts General Hospital, US.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=WAVELENGTHS,
            # From the SNIRF probe. The paper reports 2 sources and 4 detectors
            # per hemisphere.
            n_sources=6,
            n_detectors=10,
            n_short_channels=0,
            # montage-toolkit positions, constructed from the SNIRF 2D optode
            # positions and reference positions C3/C5/C4/C6.
            sensor_positions="3d",
            # SNIRF aux1-aux8.
            other_modalities=["unlabelled aux"],
        ),
        # Demographics of the released subjects are not available.
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="head, face and upper-body movement",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            # The paper's duration. The BIDS events report 10 s.
            trial_duration=TRIAL_DURATION,
            # Event labels are the instruction texts, presented with the
            # Psychophysics Toolbox.
            stimulus_type="textual cue",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Meryem A. Yücel",
                "Juliette Selb",
                "David A. Boas",
                "Sydney S. Cash",
                "Robert J. Cooper",
            ],
            institution="Massachusetts General Hospital",
            country="US",
            repository="OpenNeuro",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC0",
            publication_year=2014,
        ),
        # 4 of the 7 subjects. The other 3 have 70 trials, 10 per class.
        data_structure=DataStructureMetadata(
            n_trials=35,
            n_trials_per_class={label: 5 for label in EVENTS},
            trials_context="per subject",
        ),
        file_format="BIDS SNIRF",
    )

    _bids_task = TASK
    _bids_session = SESSION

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

    def _load_raw(self, bids_path, subject):
        raw = super()._load_raw(bids_path, subject)
        # The recording carries only a 2D layout.
        raw.set_montage(self._load_montage_from_json(MONTAGE_PATH)[0])
        # SNIRF has 2 marks per event so we use BIDS events which look valid
        events = self._read_bids_events(bids_path)
        unknown = set(events["trial_type"]) - EVENTS.keys()
        if unknown:
            raise ValueError(f"Unknown Yucel2014 motion types: {sorted(unknown)}")
        raw.set_annotations(
            mne.Annotations(
                events["onset"],
                [TRIAL_DURATION] * len(events),
                events["trial_type"],
                orig_time=raw.info["meas_date"],
            )
        )
        return raw

    def _download_subject(self, subject, path, force_update, update_path, verbose):
        del update_path, verbose
        return str(
            download_openneuro_dataset_files(
                OPENNEURO_ID,
                self.code,
                path,
                self._openneuro_file_paths(subject),
                force_update,
            )
        )

    def _openneuro_file_paths(self, subject):
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        files = build_bids_fnirs_file_paths(
            self._bids_subject(subject),
            SESSION,
            [(TASK, "01")],
            include_sessions=True,
        )
        return [
            "dataset_description.json",
            "participants.json",
            "participants.tsv",
            *files,
        ]
