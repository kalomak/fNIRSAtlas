"""Peng2018 electrical-pain fNIRS dataset (OpenNeuro ds005777)."""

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

MONTAGE_PATH = Path(__file__).parent / "montages" / "peng2018_pain_montage_3d.json"
OPENNEURO_ID = "ds005777"
SUBJECTS = [2, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
EVENTS = {"ElectricalVAS3": 1, "ElectricalVAS7": 2}
CODE = "Peng2018FnirsPain"
PARADIGM = "fnirsPain"
DOI = "10.3389/fnhum.2018.00394"
SFREQ = 25.0
SESSIONS = ["1", "2"]
RUNS = [("Electrical", f"{run:02d}") for run in range(1, 5)]
TASK_RENAMES = {(9, "2"): "TactilePerception", (10, "2"): "TactilePerception"}
# After correcting one malformed source onset, selected events are 30 s apart.
INTERVAL = [-2, 15]


class Peng2018FnirsPain(BaseBIDSFNIRSDataset):
    """Peng2018 electrical pain fNIRS dataset.

    Innocuous (VAS 3/10) and noxious (VAS 7/10) electrical stimuli to the left
    thumb, 5 s each followed by 25 s rest, six of each per run. Each subject
    received oral morphine at one visit and placebo at the other in a
    randomized double-blind crossover. Runs 1-4 are pre-treatment and 30, 60
    and 90 min post-treatment [1]_.

    Notes
    -----
    Eight trials marked with value -1 in the source events are excluded. The
    extra run ``sub-018/ses-2/run-00`` is not loaded.

    References
    ----------
    .. [1] Peng, K., Yücel, M. A., Steele, S. C., Bittner, E. A., Aasted, C. M.,
           Hoeft, M. A., Lee, A., George, E. E., Boas, D. A., Becerra, L., &
           Borsook, D. (2018). Morphine attenuates fNIRS signal associated with
           painful stimuli in the medial frontopolar cortex (medial BA 10).
           Frontiers in Human Neuroscience, 12, 394.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 66},
            hardware="TechEn CW7",
            # Recorded at Massachusetts General Hospital, US.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[690.0, 830.0],
            n_sources=9,
            # 12 long and nine 8 mm short-separation detectors.
            n_detectors=21,
            n_short_channels=9,
            # montage-toolkit positions, constructed from the SNIRF 2D optode
            # positions and reference positions C2/C4/C6/F3/F7/Fp1/Fp2.
            sensor_positions="3d",
            other_modalities=["unlabelled aux"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": len(SUBJECTS)},
            handedness={"right": len(SUBJECTS)},
            age_mean=29.0,
            age_std=5.0,
            age_min=22.0,
            age_max=37.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="electrical pain perception",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=5.0,
            stimulus_type="electrical stimulation",
            stimulus_modalities=["somatosensory"],
            primary_modality="somatosensory",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Ke Peng",
                "Meryem A. Yücel",
                "Sarah C. Steele",
                "Edward A. Bittner",
                "Christopher M. Aasted",
                "Mark A. Hoeft",
                "Arielle Lee",
                "Edward E. George",
                "David A. Boas",
                "Lino Becerra",
                "David Borsook",
            ],
            institution="Massachusetts General Hospital",
            country="US",
            repository="OpenNeuro",
            data_url="https://doi.org/10.18112/openneuro.ds005777.v1.0.1",
            license="CC0",
            publication_year=2018,
        ),
        # Recorded trials, before the eight source exclusions.
        data_structure=DataStructureMetadata(
            n_trials=96,
            n_trials_per_class={label: 48 for label in EVENTS},
            trials_context="per subject",
        ),
        sessions_per_subject=len(SESSIONS),
        runs_per_session=len(RUNS),
        file_format="BIDS SNIRF",
    )

    _bids_subject_format = "{:03d}"
    _bids_task = ("Electrical", "TactilePerception")

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=len(SESSIONS),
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
        # Use BIDS events since it contains exclusion information
        events_path = bids_path.copy().update(suffix="events", extension=".tsv").fpath
        events = self._load_events(
            events_path, subject, bids_path.session, bids_path.run
        )
        events = events[~events["excluded"]]
        raw.set_annotations(
            mne.Annotations(
                events["onset"],
                events["duration"],
                events["trial_type"],
                orig_time=raw.info["meas_date"],
            )
        )
        return raw

    def _load_events(self, path, subject=None, session=None, run=None):
        """Load events and normalize inconsistent source labels."""
        events = pd.read_csv(path, sep="\t")

        # This file has events:
        # 30, 36, 60, 90, ... 330
        # we assume 36 is a types and assign:
        # 30, 60, 90, ... 330, 360
        if (subject, session, run) == (10, "1", "02"):
            events.loc[events["onset"] == 36, "onset"] = 360

        events["trial_type"] = events["trial_type"].str.replace(" ", "")
        unknown = set(events["trial_type"]) - EVENTS.keys()
        if unknown:
            raise ValueError(
                f"Unknown Peng2018FnirsPain trial types: {sorted(unknown)}"
            )
        events["excluded"] = events["value"].astype(int) == -1
        events["value"] = events["trial_type"].map(EVENTS)
        return events.sort_values("onset", ignore_index=True)

    def get_additional_metadata(self, subject, session, run):
        """Return normalized events metadata, including source exclusions."""
        paths = [
            path
            for path in self.bids_paths(subject)
            if path.session == session and path.run == run
        ]
        if len(paths) != 1:
            raise ValueError(f"Expected one BIDS path, found {len(paths)}")
        events_path = paths[0].copy().update(suffix="events", extension=".tsv").fpath
        events = self._load_events(events_path, subject, session, run)
        events = events[~events["excluded"]].copy()
        return events.assign(subject=subject, session=session, run=run)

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
        bids_subject = self._bids_subject(subject)
        files = [
            "dataset_description.json",
            "participants.json",
            "participants.tsv",
            f"sub-{bids_subject}/sub-{bids_subject}_sessions.tsv",
        ]
        for session in SESSIONS:
            task = TASK_RENAMES.get((subject, session), "Electrical")
            runs = [(task, run) for _, run in RUNS]
            files.extend(build_bids_fnirs_file_paths(bids_subject, session, runs))
        return files
