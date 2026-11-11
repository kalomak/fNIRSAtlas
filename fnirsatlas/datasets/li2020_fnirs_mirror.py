"""Li2020 mirror-neuron motor-complexity dataset (OpenNeuro ds005935)."""

from pathlib import Path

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
from .preprocessing import (
    _interpolate_bad_segments_temporal,
    _mark_bad_segments_by_hampel,
)

OPENNEURO_ID = "ds005935"
DOI = "10.1038/s41598-020-67327-5"
DATA_DOI = "10.18112/openneuro.ds005935.v1.0.0"
PARADIGM = "fnirsMultitask"
SFREQ = 25.0
SUBJECTS = [
    6082,
    6083,
    6084,
    6085,
    6086,
    6087,
    6089,
    6090,
    6091,
    6101,
    6105,
    6106,
    6107,
    6108,
    6109,
    6110,
    6112,
    6113,
    6114,
    6115,
    6116,
]
EVENTS = {
    "EasyObservation": 1,
    "DifficultObservation": 2,
    "EasyExecution": 3,
    "DifficultExecution": 4,
    "Control": 5,
}
TASK = "MirrorNeuron"
SESSION = "01"
RUNS = (1, 2, 3)
# Source event onsets are at least 6.04 s apart.
INTERVAL = [-2, 4]
# Seven trials per class in each of three runs.
TRIALS_PER_CLASS = 7 * len(RUNS)

MONTAGE_PATH = Path(__file__).parent / "montages" / "li2020_montage_3d.json"


class Li2020FnirsMirror(BaseBIDSFNIRSDataset):
    """Li2020 observed and executed hand actions with two complexity levels.

    Participants watched videos of a right hand placing a card into an open box
    (easy) or a narrow slot (difficult), performed the same actions with their
    right hand after a numeric cue, or watched a control video without hand
    action [1]_.

    Notes
    -----
    Subject 6110 has a fourth run in the release.

    References
    ----------
    .. [1] Li, X., Krol, M. A., Jahani, S., Boas, D. A., Tager-Flusberg, H., &
           Yücel, M. A. (2020). Brain correlates of motor complexity during
           observed and executed actions. Scientific Reports, 10, 10965.
           https://doi.org/10.1038/s41598-020-67327-5
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 120},
            hardware="TechEn CW7",
            # Recorded in Boston, USA.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[690.0, 830.0],
            n_sources=16,
            # 24 long-separation (~3 cm) and 8 short-separation (~8 mm) detectors.
            n_detectors=32,
            n_short_channels=8,
            # The SNIRF files hold a 2D layout only. montage-toolkit positions:
            # the published mean digitized optode positions (Table S1), centered
            # on their best-fit sphere. Short-separation detectors are not
            # tabulated and are placed 8 mm from their source toward the vertex,
            # as in the 2D layout.
            sensor_positions="3d",
            # SNIRF aux1-aux4 carry signals with no names or units.
            other_modalities=["unlabelled aux"],
        ),
        # Enrolled participants. The OpenfNIRS table reports 18.
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"female": 12, "male": 9},
            handedness={"right": 19, "left": 2},
            age_mean=33.5,
            age_std=15.5,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="hand action observation and execution",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            # Paper value. The BIDS event sidecars give 5 s.
            trial_duration=4.0,
            stimulus_type="video clips and numeric cues",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Xinge Li",
                "Manon A. Krol",
                "Sahar Jahani",
                "David A. Boas",
                "Helen Tager-Flusberg",
                "Meryem A. Yücel",
            ],
            institution="Boston University",
            country="US",
            repository="OpenNeuro",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC0",
            publication_year=2020,
        ),
        # Three runs of 35 trials.
        data_structure=DataStructureMetadata(
            n_trials=TRIALS_PER_CLASS * len(EVENTS),
            n_trials_per_class={label: TRIALS_PER_CLASS for label in EVENTS},
            trials_context="per subject",
        ),
        runs_per_session=len(RUNS),
        file_format="BIDS SNIRF",
    )
    _bids_task = TASK
    _bids_session = SESSION

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=EVENTS,
            code="Li2020FnirsMirror",
            interval=INTERVAL,
            paradigm=PARADIGM,
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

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

    def _load_raw(self, bids_path, subject):
        raw = super()._load_raw(bids_path, subject)
        raw.set_montage(self._load_montage_from_json(MONTAGE_PATH)[0])

        # Each SNIRF duplicates every stimulus in two HDF5 groups. Replace
        # those numeric annotations with the authoritative BIDS event sidecar.
        events = self._read_bids_events(bids_path)
        unknown = set(events["trial_type"]) - EVENTS.keys()
        if unknown:
            raise ValueError(
                f"Unknown Li2020FnirsMirror trial types: {sorted(unknown)}"
            )
        raw.set_annotations(
            mne.Annotations(
                events["onset"],
                events["duration"],
                events["trial_type"],
                orig_time=raw.info["meas_date"],
            )
        )
        # This dataset has a lot of short massive amplitude spikes
        raw = _mark_bad_segments_by_hampel(raw)
        # Temporally interpolate 1 sample spikes.
        # Longer ones stay annotated as BAD.
        raw = _interpolate_bad_segments_temporal(raw, max_samples=1)
        return raw

    def _openneuro_file_paths(self, subject):
        bids_subject = self._bids_subject(subject)
        subject_base = f"sub-{bids_subject}"
        session_base = f"{subject_base}/ses-{SESSION}"
        nirs_base = f"{session_base}/nirs/{subject_base}_ses-{SESSION}"
        files = [
            "dataset_description.json",
            f"{subject_base}/{subject_base}_sessions.tsv",
            f"{session_base}/{subject_base}_ses-{SESSION}_scans.tsv",
            f"{nirs_base}_coordsystem.json",
            f"{nirs_base}_optodes.json",
            f"{nirs_base}_optodes.tsv",
        ]
        runs = (*RUNS, 4) if subject == 6110 else RUNS
        for run in runs:
            run_base = f"{nirs_base}_task-{TASK}_run-{run}"
            files.extend(
                f"{run_base}_{suffix}"
                for suffix in (
                    "channels.tsv",
                    "events.json",
                    "events.tsv",
                    "nirs.json",
                    "nirs.snirf",
                )
            )
        return files
