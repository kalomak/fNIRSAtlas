"""Ajra2026 multimodal cognitive-motor dataset (OpenNeuro ds007554)."""

from typing import ClassVar

import mne
from moabb.datasets.metadata.schema import (
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParticipantMetadata,
)

from .bids_base import BaseBIDSFNIRSDataset
from .metadata import FnirsAcquisitionMetadata
from .openneuro import download_openneuro_dataset_files

DOI = "10.1038/s41597-026-08125-y"
DATA_DOI = "10.18112/openneuro.ds007554.v1.0.0"
OPENNEURO_ID = "ds007554"
CODE = "Ajra2026FnirsMultitask"
PARADIGM = "fnirsMultitask"
# sub-001 .snirf time vector. sub-001 to sub-020 are nominally 10 Hz, with
# 9.99987-10.00016 Hz in the time vectors. sub-021 to sub-030 are recorded at
# 50 Hz.
SFREQ = 9.999895
SESSIONS = ("01", "02", "03")
TASKS = [
    "activemotor",
    "full",
    "mentalarithmetic",
    "motorimagery",
    "nback",
    "nbackarithmetic",
    "passivemotor",
]
RUNS = {task: f"{index}{task}" for index, task in enumerate(TASKS)}
EVENTS = {
    "mental_arithmetic": 1,  # spoken number or operation, updates the running sum
    "nback_non_target": 2,  # spoken digit, no 2-back match, no press
    "2-back": 3,  # spoken digit matching two back, button press
    "right_motor_imagery": 4,  # beep, imagine moving the right arm
    "passive_right_arm": 5,  # onset of a Biodex-driven right-arm movement
    "right_arm": 6,  # beep, move the right arm voluntarily
    "nback_arithmetic_non_target": 7,  # running-sum condition not met, no press
    "nback_arithmetic": 8,  # running-sum condition met, button press
    "nback_arithmetic_right_arm_non_target": 9,  # condition not met, no movement
    "nback_arithmetic_right_arm": 10,  # condition met, move the right arm
}
# Events per class in one complete session, counted from the events.tsv
# sidecars. The paper reports 72 N-back events and 18 motor imagery cues.
TRIALS_PER_SESSION = {
    "mental_arithmetic": 72,
    "nback_non_target": 102,
    "2-back": 18,
    "right_motor_imagery": 19,
    "passive_right_arm": 18,
    "right_arm": 18,
    "nback_arithmetic_non_target": 54,
    "nback_arithmetic": 18,
    "nback_arithmetic_right_arm_non_target": 54,
    "nback_arithmetic_right_arm": 18,
}
EVENT_RENAMES = {
    "activemotor": {"target": "right_arm"},
    "full": {
        "trigger": "nback_arithmetic_right_arm_non_target",
        "target": "nback_arithmetic_right_arm",
    },
    "mentalarithmetic": {"target": "mental_arithmetic"},
    "motorimagery": {"target": "right_motor_imagery"},
    "nback": {
        "trigger": "nback_non_target",
        "target": "2-back",
    },
    "nbackarithmetic": {
        "trigger": "nback_arithmetic_non_target",
        "target": "nback_arithmetic",
    },
    "passivemotor": {"target": "passive_right_arm"},
}
SESSIONS_BY_SUBJECT: dict[int, tuple[str, ...]] = {
    subject: SESSIONS for subject in range(1, 31)
}
SESSIONS_BY_SUBJECT[8] = ("03",)
SESSIONS_BY_SUBJECT[14] = ("02", "03")
MISSING_TASKS_BY_SESSION = {
    (1, "03"): ("full",),
    (2, "03"): ("passivemotor",),
    (3, "01"): ("nback",),
    (3, "02"): ("nbackarithmetic",),
    (4, "02"): ("nbackarithmetic",),
    (5, "02"): ("mentalarithmetic",),
    (5, "03"): ("passivemotor",),
    (6, "02"): ("nbackarithmetic",),
    (6, "03"): ("motorimagery",),
    (7, "01"): ("activemotor",),
    (7, "02"): ("nbackarithmetic",),
    (9, "01"): ("passivemotor",),
    (10, "03"): ("passivemotor",),
    (12, "01"): ("activemotor", "full", "mentalarithmetic", "nbackarithmetic"),
    (12, "02"): (
        "activemotor",
        "full",
        "mentalarithmetic",
        "nbackarithmetic",
        "passivemotor",
    ),
    (12, "03"): (
        "activemotor",
        "full",
        "mentalarithmetic",
        "nbackarithmetic",
        "passivemotor",
    ),
    (13, "01"): (
        "activemotor",
        "full",
        "mentalarithmetic",
        "motorimagery",
        "nbackarithmetic",
    ),
    (13, "02"): ("activemotor", "full", "mentalarithmetic", "nbackarithmetic"),
    (13, "03"): ("activemotor", "full", "mentalarithmetic", "nbackarithmetic"),
    (14, "02"): ("passivemotor",),
    (14, "03"): ("passivemotor",),
    (15, "01"): ("passivemotor",),
    (15, "02"): ("passivemotor",),
    (15, "03"): ("activemotor", "passivemotor"),
    (16, "03"): ("passivemotor",),
    (17, "02"): ("passivemotor",),
    (17, "03"): ("motorimagery", "passivemotor"),
    (18, "03"): (
        "activemotor",
        "mentalarithmetic",
        "motorimagery",
        "passivemotor",
    ),
    (20, "01"): ("nback",),
    (20, "02"): ("passivemotor",),
    (20, "03"): ("activemotor", "nbackarithmetic", "passivemotor"),
    (21, "01"): ("passivemotor",),
    (21, "02"): ("activemotor", "full", "mentalarithmetic", "passivemotor"),
    (21, "03"): ("full", "passivemotor"),
    (22, "01"): ("nbackarithmetic",),
    (22, "02"): ("passivemotor",),
    (22, "03"): ("passivemotor",),
    (23, "01"): ("passivemotor",),
    (23, "02"): (
        "activemotor",
        "full",
        "mentalarithmetic",
        "nbackarithmetic",
        "passivemotor",
    ),
    (23, "03"): ("activemotor", "mentalarithmetic", "passivemotor"),
    (24, "01"): ("passivemotor",),
    (24, "02"): ("passivemotor",),
    (26, "02"): ("passivemotor",),
    (27, "01"): ("passivemotor",),
    (27, "02"): ("passivemotor",),
    (27, "03"): ("passivemotor",),
    (28, "03"): ("nbackarithmetic",),
    (29, "01"): ("passivemotor",),
    (29, "02"): ("passivemotor",),
    (30, "01"): ("passivemotor",),
    (30, "02"): ("passivemotor",),
    (30, "03"): ("passivemotor",),
}


def tasks_for_session(subject, session):
    """Return the published fNIRS tasks for one source session."""
    missing = MISSING_TASKS_BY_SESSION.get((subject, session), ())
    return tuple(task for task in TASKS if task not in missing)


def _fix_optode_scale(raw):
    """Scale optode positions stored in cm although the SNIRF declares mm."""
    positions = raw.get_montage().get_positions()
    ch_pos = {name: 10 * pos for name, pos in positions["ch_pos"].items()}
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=positions["nasion"],
        lpa=positions["lpa"],
        rpa=positions["rpa"],
        coord_frame=positions["coord_frame"],
    )
    return raw.set_montage(montage)


class Ajra2026FnirsMultitask(BaseBIDSFNIRSDataset):
    """Ajra2026 cognitive, motor and cognitive-motor multitask dataset.

    Seven 3-minute tasks in random order, repeated in three sessions: mental
    arithmetic, auditory 2-back, right-arm motor imagery, passive and active
    right-arm movement on a Biodex dynamometer, N-back arithmetic, and N-back
    arithmetic answered by arm movement [1]_. Each task recording is a run of
    its session.

    Notes
    -----
    Recording-only: event durations of 0.5-2 s differ between tasks and
    onsets are 1.5-13 s apart, too short for the fNIRS response.
    52 of the 87 published sessions lack one to five tasks. sub-008 has only
    session 03 and sub-014 only sessions 02 and 03.

    References
    ----------
    .. [1] Ajra, Z., Vergotte, G., Perrey, S., Evra, L., Pla, S., Dray, G.,
           Montmain, J., & Xu, B. (2026). An Open-Access Multi-modal Dataset
           for Cognitive, Motor and Cognitive-Motor Tasks. Scientific Data.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            # Majority rate. The 50 Hz recordings declare 10 Hz in their
            # nirs.json sidecars.
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 32},
            # Prefrontal OctaMon and sensorimotor OctaMon+, 8 sources and 2
            # detectors each.
            hardware="Artinis OctaMon and OctaMon+",
            # Recorded in Montpellier, France.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=[760.0, 850.0],
            n_sources=16,
            n_detectors=4,
            n_short_channels=0,
            # Optode positions from the .snirf files.
            sensor_positions="3d",
            # EMG only in the passive motor task, push button only in N-back
            # tasks.
            other_modalities=["EEG", "ECG", "EMG", "push button", "dynamometer"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SESSIONS_BY_SUBJECT),
            gender={"female": 18, "male": 12},
            handedness={"right": 30},
            age_mean=25.5,
            age_std=5.4,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="cognitive, motor and cognitive-motor multitask",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            stimulus_type="auditory digits and beeps",
            stimulus_modalities=["auditory"],
            primary_modality="auditory",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Zaineb Ajra",
                "Grégoire Vergotte",
                "Stéphane Perrey",
                "Lilian Evra",
                "Simon Pla",
                "Gérard Dray",
                "Jacky Montmain",
                "Binbin Xu",
            ],
            institution="EuroMov Digital Health in Motion, Univ Montpellier, "
            "IMT Mines Ales",
            country="FR",
            repository="OpenNeuro",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC0",
            publication_year=2026,
        ),
        # Complete subjects, three sessions of all seven tasks.
        data_structure=DataStructureMetadata(
            n_trials=len(SESSIONS) * sum(TRIALS_PER_SESSION.values()),
            n_trials_per_class={
                label: len(SESSIONS) * n for label, n in TRIALS_PER_SESSION.items()
            },
            trials_context="per subject",
        ),
        sessions_per_subject=len(SESSIONS),
        runs_per_session=len(TASKS),
        file_format="BIDS SNIRF",
        external_links={"arxiv": "https://arxiv.org/abs/2603.22933"},
    )

    _bids_subject_format = "{:03d}"
    _bids_task: ClassVar = list(TASKS)

    def __init__(self, subjects=None, sessions=None):
        self.tasks_by_session = {
            subject: {
                session: tasks_for_session(subject, session)
                for session in source_sessions
            }
            for subject, source_sessions in SESSIONS_BY_SUBJECT.items()
        }
        super().__init__(
            subjects=list(SESSIONS_BY_SUBJECT),
            sessions_per_subject=len(SESSIONS),
            events=EVENTS,
            code=CODE,
            interval=None,
            paradigm=PARADIGM,
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    def _get_single_subject_data(self, subject):
        sessions = {}
        for bids_path in self.bids_paths(subject):
            session = bids_path.session
            task = bids_path.task
            if session is None or task not in TASKS:
                raise ValueError(f"Missing session or task entity in {bids_path}")
            sessions.setdefault(session, {})[RUNS[task]] = self._standardize_raw(
                self._load_raw(bids_path, subject)
            )
        return sessions

    def _load_raw(self, bids_path, subject):
        raw = _fix_optode_scale(super()._load_raw(bids_path, subject))
        events = self._read_bids_events(bids_path)
        event_renames = EVENT_RENAMES[bids_path.task]
        unknown = set(events["trial_type"]) - event_renames.keys() - {"start"}
        if unknown:
            raise ValueError(f"Unknown events for task {bids_path.task}: {unknown}")
        events = events[events["trial_type"] != "start"]
        raw.set_annotations(
            mne.Annotations(
                events["onset"],
                events["duration"],
                events["trial_type"].map(event_renames),
                orig_time=raw.info["meas_date"],
            )
        )
        return raw

    def _download_subject(self, subject, path, force_update, update_path, verbose):
        del update_path, verbose
        return str(
            download_openneuro_dataset_files(
                OPENNEURO_ID,
                CODE,
                path,
                self._openneuro_file_paths(subject),
                force_update,
            )
        )

    def _openneuro_file_paths(self, subject):
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        bids_subject = self._bids_subject(subject)
        files = ["dataset_description.json", "participants.json", "participants.tsv"]
        for session, tasks in self.tasks_by_session[subject].items():
            base = (
                f"sub-{bids_subject}/ses-{session}/nirs/"
                f"sub-{bids_subject}_ses-{session}"
            )
            for task in tasks:
                task_base = f"{base}_task-{task}"
                files.extend(
                    f"{task_base}_{suffix}"
                    for suffix in (
                        "channels.tsv",
                        "events.tsv",
                        "nirs.json",
                        "nirs.snirf",
                    )
                )
        return files
