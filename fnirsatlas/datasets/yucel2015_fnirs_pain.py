"""Yucel2015 pain and motor task fNIRS dataset (OpenNeuro ds005776)."""

from pathlib import Path

import mne
import pandas as pd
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

MONTAGE_PATH = Path(__file__).parent / "montages" / "yucel2015_montage_3d.json"
OPENNEURO_ID = "ds005776"
SUBJECTS = [356, 362, 364, 365, 366, 371, 372, 375, 376, 378, 380]
EVENTS = {
    "ElectricalVAS3": 1,
    "ElectricalVAS7": 2,
    "ThermalVAS3": 3,
    "ThermalVAS7": 4,
    "FingerTapping": 5,
    "MotorImagery": 6,
}
CODE = "Yucel2015FnirsPain"
PARADIGM = "fnirsMultitask"
DOI = "10.1038/srep09469"
SFREQ = 50.0
# Selected onsets within a recording are at least 27 s apart.
INTERVAL = [-2, 15]
TASK_RUNS = [
    ("Electrical", "01"),
    ("FingerTapping", "01"),
    ("Imagery", "01"),
    ("Thermal", "01"),
]
# Most event files name the condition in trial_type. These three files instead
# contain "1" for every trial, so use their subject, task, and run to restore
# the condition name.
BROKEN_TRIAL_TYPES = {
    (376, "FingerTapping", "01"): "FingerTapping",
    (378, "Imagery", "01"): "MotorImagery",
    (378, "Thermal", "01"): "ThermalVAS3",
}


class Yucel2015FnirsPain(BaseBIDSFNIRSDataset):
    """Yucel2015 electrical pain, thermal pain and motor task dataset.

    Innocuous (VAS 3/10) and noxious (VAS 7/10) electrical stimulation of the
    left thumb, thermal stimulation at the same two pain levels, left-hand
    finger tapping and motor imagery, each lasting 5 s followed by 25 s rest
    [1]_ [2]_.

    Notes
    -----
    The papers describe only the electrical and finger-tapping tasks. The
    resting-state recording of subject 365, events with missing onsets and
    the 10 trials marked with value -1 in the source are excluded. Subjects
    376 and 378 have incomplete thermal recordings, and subject 380 has only
    electrical and finger-tapping recordings.

    References
    ----------
    .. [1] Yücel, M. A., Aasted, C. M., Petkov, M. P., Borsook, D., Boas, D. A.,
           & Becerra, L. (2015). Specificity of hemodynamic brain responses to
           painful stimuli: a functional near-infrared spectroscopy study.
           Scientific Reports, 5, 9469.
    .. [2] Yücel, M. A., Selb, J., Aasted, C. M., Petkov, M. P., Becerra, L.,
           Borsook, D., & Boas, D. A. (2015). Short separation regression
           improves statistical significance and better localizes the
           hemodynamic response obtained by near-infrared spectroscopy for
           tasks with differing autonomic responses. Neurophotonics, 2(3),
           035005.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 102},
            hardware="TechEn CW6",
            # Recorded at Massachusetts General Hospital, US.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[690.0, 830.0],
            # Optode counts from the BIDS channels.tsv. The papers report 11
            # sources, 16 long and 11 short separation detectors.
            n_sources=15,
            n_detectors=31,
            n_short_channels=15,
            # montage-toolkit positions, constructed from the SNIRF 2D optode
            # positions and C3/C4/T7/T8/Cz/Fpz/Fp1/Fp2/F7/F8 reference positions.
            sensor_positions="3d",
            # SNIRF aux1-aux8.
            other_modalities=["unlabelled aux"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": len(SUBJECTS)},
            handedness={"right": len(SUBJECTS)},
            age_mean=28.0,
            age_std=5.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="pain stimulation and motor tasks",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=5.0,
            # The papers do not describe the finger-tapping and imagery cues.
            stimulus_type="electrical and thermal pain",
            stimulus_modalities=["tactile"],
            primary_modality="tactile",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Meryem A. Yücel",
                "Juliette Selb",
                "Christopher M. Aasted",
                "Mihayl P. Petkov",
                "Lino Becerra",
                "David Borsook",
                "David A. Boas",
            ],
            institution="Massachusetts General Hospital",
            country="US",
            repository="OpenNeuro",
            data_url="https://doi.org/10.18112/openneuro.ds005776.v1.0.1",
            license="CC0",
            publication_year=2015,
        ),
        # 12 trials per class in the papers and the BIDS events.
        data_structure=DataStructureMetadata(
            n_trials=12 * len(EVENTS),
            n_trials_per_class={label: 12 for label in EVENTS},
            trials_context="per subject",
        ),
        # Matches the constructor. Each recording is a pseudo-session.
        sessions_per_subject=2,
        file_format="BIDS SNIRF",
        external_links={
            "neurophotonics_paper": "https://doi.org/10.1117/1.NPh.2.3.035005",
        },
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=2,
            events=EVENTS,
            code=CODE,
            interval=INTERVAL,
            paradigm=PARADIGM,
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    # Tasks reuse the same BIDS session/run, so each recording needs a
    # pseudo-session to prevent MOABB's session/run mapping overwriting it.
    def _get_single_subject_data(self, subject):
        return {
            session: {
                bids_path.run or "0": self._standardize_raw(
                    self._load_raw(bids_path, subject)
                )
            }
            for session, bids_path in self._session_paths(subject).items()
        }

    def _session_paths(self, subject):
        tasks = {task for task, _ in TASK_RUNS}
        paths = sorted(
            (path for path in self.bids_paths(subject) if path.task in tasks),
            key=lambda path: path.basename,
        )
        return {
            f"{index}{path.task}Run{path.run or '0'}": path
            for index, path in enumerate(paths, start=1)
        }

    # MOABB's BIDS metadata lookup cannot resolve our pseudo-sessions, and
    # these events also require the dataset-specific corrections below.
    def get_additional_metadata(self, subject, session, run):
        """Return events metadata for a MOABB pseudo-session."""
        bids_path = self._session_paths(subject)[session]
        if run != (bids_path.run or "0"):
            raise ValueError(f"Run {run!r} does not belong to session {session!r}")
        events_path = bids_path.copy().update(suffix="events", extension=".tsv").fpath
        return self._load_events(
            events_path, int(subject), bids_path.task, bids_path.run
        )

    def _load_raw(self, bids_path, subject):
        """Load one recording, replacing its 2D layout and source annotations."""
        raw = super()._load_raw(bids_path, subject)
        raw.set_montage(self._load_montage_from_json(MONTAGE_PATH)[0])
        events_path = bids_path.copy().update(suffix="events", extension=".tsv").fpath
        events = self._load_events(events_path, subject, bids_path.task, bids_path.run)
        # Several recordings stop 1-3 s after their last stimulus, so drop
        # events whose epoch interval does not fit inside the recording.
        events = self._events_with_full_epoch(events, raw)
        raw.set_annotations(
            mne.Annotations(
                events["onset"],
                events["duration"],
                events["trial_type"],
                orig_time=raw.info["meas_date"],
            )
        )
        return raw

    def _load_events(self, path, subject, task, run):
        """Load events and correct known inconsistencies in the dataset."""
        events = pd.read_csv(path, sep="\t")
        events = events[events["onset"].notna()].copy()
        override = BROKEN_TRIAL_TYPES.get((subject, task, run))
        if override is not None:
            events["trial_type"] = override
        unknown = set(events["trial_type"].astype(str)) - EVENTS.keys()
        if unknown:
            raise ValueError(
                f"Unknown Yucel2015FnirsPain trial types: {sorted(unknown)}"
            )
        # The source marks excluded trials with value -1.
        events = events[events["value"].astype(int) != -1].copy()
        events["value"] = events["trial_type"].map(EVENTS)
        return events

    def _task_runs(self, subject):
        """Return the recordings present for a subject in OpenNeuro ds005776."""
        # Subject 365 has a 'Resting' recording that has Electrical events that
        # do not match the recording lenght. Excluded.
        if subject == 380:
            return TASK_RUNS[:2]
        runs = list(TASK_RUNS)
        if subject == 366:
            runs.append(("FingerTapping", "02"))
        if subject == 376:
            runs.extend([("FingerTapping", "02"), ("Thermal", "02")])
        return runs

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
            "1",
            self._task_runs(subject),
            include_sessions=True,
        )
        return [
            "dataset_description.json",
            "participants.json",
            "participants.tsv",
            *files,
        ]
