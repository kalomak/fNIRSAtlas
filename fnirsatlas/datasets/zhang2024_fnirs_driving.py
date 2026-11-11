"""Zhang2024 automated-driving risk cognition dataset (OpenNeuro ds004973)."""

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

OPENNEURO_ID = "ds004973"
CODE = "Zhang2024FnirsDriving"
DOI = "10.1038/s41597-024-03353-6"
DATA_DOI = "10.18112/openneuro.ds004973.v1.0.1"
PARADIGM = "fnirsDriving"
SFREQ = 50.0
N_PAIRS = 8
# SNIRF probe wavelengths. The paper states nominal 760 and 850 nm.
WAVELENGTHS_NM = [757.0, 844.0]
MONTAGE_PATH = Path(__file__).parent / "montages" / "zhang2024_montage_3d.json"
SUBJECTS = list(range(1, 21))
# Each participant rode 12 VTD segments, stored as BIDS tasks 1-12. 18
# recordings were removed from the source release because they were not
# recorded correctly.
TASKS = [str(task) for task in range(1, 13)]
MISSING_TASKS = {
    4: {"5"},
    5: {"6", "7"},
    6: {"3", "7"},
    8: {"6"},
    10: {"9"},
    13: {"7", "8"},
    15: {"10", "11"},
    18: {"2", "12"},
    19: {"9"},
    20: {"2", "3", "7", "8"},
}
# These published SNIRF files are truncated: each is shorter than the end of
# file stored in its HDF5 superblock, so it cannot be opened.
TRUNCATED_TASKS = {
    1: {"8", "11"},
    2: {"2", "7"},
    3: {"2"},
    5: {"1", "4"},
    6: {"4", "6", "11"},
    7: {"3", "10"},
    9: {"2", "9"},
    10: {"1", "2"},
    11: {"3", "6"},
    12: {"1"},
    13: {"6"},
    16: {"10"},
    18: {"1"},
    19: {"1", "2", "8"},
}
# Source scenario codes (events.tsv trial_type). Each event marks the
# scenario's split point, where its kinetic energy field reaches 0.05. The
# source defines the episode before it as low risk and after it as high risk,
# but gives no scenario start or end. Distances are to the ego vehicle.
SCENARIOS = {
    1: "lead_cut_out_right",  # lead at 50 km/h cuts out right at 50 m
    2: "lead_cut_out_left",  # lead at 40 km/h cuts out left at 25 m
    3: "lead_brake_long",  # lead brakes 50 to 20 km/h at 35 m, cuts out at 19 m
    4: "cut_in_left_short",  # 40 km/h vehicle cuts in from left at 25 m
    5: "cut_in_right_short",  # 40 km/h vehicle cuts in from right at 35 m
    6: "cut_in_right_long",  # 40 km/h vehicle cuts in from right at 60 m
    7: "lead_brake_short",  # lead brakes 55 to 10 km/h at 40 m, cuts out at 18 m
    8: "cut_in_left_long",  # 40 km/h vehicle cuts in from left at 60 m
    9: "right_lane_no_cut_in",  # 40 km/h vehicle stays in the right lane
    10: "pedestrian_cross_from_right",  # crosses at 10.91 km/h, starts at 55 m
    11: "pedestrian_cross_from_left",  # crosses at 10.91 km/h, starts at 120 m
    12: "pedestrian_stand_left",  # stands on the left, does not cross
    13: "pedestrian_stand_right",  # stands on the right, does not cross
    14: "left_lane_no_cut_in",  # 40 km/h vehicle stays in the left lane
}
EVENTS = {name: code for code, name in SCENARIOS.items()}
# Scenarios per subject over the 12 segments, from Table 2 of the paper.
SCENARIOS_PER_SUBJECT = {
    "lead_cut_out_right": 9,
    "lead_cut_out_left": 14,
    "lead_brake_long": 13,
    "cut_in_left_short": 28,
    "cut_in_right_short": 25,
    "cut_in_right_long": 22,
    "lead_brake_short": 14,
    "cut_in_left_long": 19,
    "right_lane_no_cut_in": 19,
    "pedestrian_cross_from_right": 33,
    "pedestrian_cross_from_left": 31,
    "pedestrian_stand_left": 19,
    "pedestrian_stand_right": 25,
    "left_lane_no_cut_in": 17,
}


class Zhang2024FnirsDriving(BaseBIDSFNIRSDataset):
    """Zhang2024 passenger driving risk cognition dataset.

    Passengers in a driving simulator watched 12 highly automated virtual test
    drive segments of about 13 min, each a random sequence of 14 cut-in,
    braking and pedestrian scenario types, while prefrontal activity was
    recorded. The ego vehicle drove straight at 70 km/h on a three-lane road.
    Each annotation marks the scenario's split point between its
    low-risk and high-risk episode, where its kinetic energy field reaches
    0.05 [1]_.

    Notes
    -----
    Not in the default benchmark: the ds004973 v1.0.1 ``events.tsv`` onsets
    are ``sample / 50`` but samples are at 100 Hz, so onsets are doubled, and
    events with ``sample`` beyond the 50 Hz recording length are missing, about
    half of them. Timing facts below are from these events. Waiting for author
    response / fix.

    Recording-only. Scenario start, end and risk values are not published, so
    episode lengths cannot be taken from the data. The paper's episodes last
    6-20 s depending on scenario. Split points are 0-185 s apart and scenarios
    sometimes overlap. In ``sub-12`` task 11 two scenarios share an onset, so
    the stim channel holds only one of them. 25 published segments are
    truncated and not loaded, leaving 197 of the 222 published segments. Key
    presses on sensing danger or hearing attention-check sounds are not in the
    published events.

    References
    ----------
    .. [1] Zhang, X., Wang, Q., Li, J., Gao, X., Li, B., Nie, B., Wang, J.,
           Zhou, Z., Yang, Y., & Wang, H. (2024). An fNIRS dataset for driving
           risk cognition of passengers in highly automated driving scenarios.
           Scientific Data, 11, 546.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": len(WAVELENGTHS_NM) * N_PAIRS},
            hardware="Artinis OctaMon",
            # BIDS PowerLineFrequency.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=WAVELENGTHS_NM,
            n_sources=8,
            n_detectors=2,
            n_short_channels=0,
            # montage-toolkit positions. The SNIRF holds a planar layout only.
            # Constructed from the OctaMon layout in Fig. 3 of the paper, with
            # detectors 1 and 2 at AF6 and AF5, the 10-05 positions nearest the
            # mean MNI coordinates of their channels in Table 3.
            sensor_positions="3d",
            # SNIRF aux1-aux9 are unlabelled, aux2-aux8 hold a date and time.
            # Key presses, video and vehicle data are not published.
            other_modalities=["unlabelled aux"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"female": 5, "male": 15},
            # Mean and std from participants.tsv.
            age_mean=29.6,
            age_std=7.5,
            age_min=21.0,
            age_max=46.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="passive viewing of automated driving scenarios",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            stimulus_type="driving simulator scenarios",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Xiaofei Zhang",
                "Qiaoya Wang",
                "Jun Li",
                "Xiaorong Gao",
                "Bowen Li",
                "Bingbing Nie",
                "Jianqiang Wang",
                "Ziyuan Zhou",
                "Yingkai Yang",
                "Hong Wang",
            ],
            institution="Tsinghua University",
            country="CN",
            repository="OpenNeuro",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC0",
            publication_year=2024,
        ),
        # Paper design of 24 analysed scenarios per segment. The published
        # events hold 7-18 split points per segment.
        data_structure=DataStructureMetadata(
            n_trials=sum(SCENARIOS_PER_SUBJECT.values()),
            n_trials_per_class=SCENARIOS_PER_SUBJECT,
            trials_context="per subject",
        ),
        runs_per_session=len(TASKS),
        file_format="BIDS SNIRF",
        external_links={
            "code": "https://github.com/benchidefeng/"
            "fNIRS-experiment-for-automated-driving-scenarios",
            "analysis_paper": "https://doi.org/10.1038/s41598-023-41549-9",
        },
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

    def _get_single_subject_data(self, subject):
        # Segments are BIDS tasks without a run entity, so the task number
        # becomes the run key.
        runs = {}
        for bids_path in self.bids_paths(subject):
            if bids_path.task not in TASKS:
                raise ValueError(f"Unexpected task entity in {bids_path}")
            run = f"{int(bids_path.task):02d}"
            runs[run] = self._standardize_raw(self._load_raw(bids_path, subject))
        return {"0": runs}

    def _load_raw(self, bids_path, subject):
        raw = super()._load_raw(bids_path, subject)
        # The recording holds a planar layout only, so optodes use the 3D montage.
        raw.set_montage(self._load_montage_from_json(MONTAGE_PATH)[0])
        events = self._read_bids_events(bids_path)
        codes = events["trial_type"].astype(float).astype(int)
        unknown = set(codes) - SCENARIOS.keys()
        if unknown:
            raise ValueError(
                f"Unknown Zhang2024FnirsDriving scenarios: {sorted(unknown)}"
            )
        raw.set_annotations(
            mne.Annotations(
                events["onset"],
                events["duration"],
                [SCENARIOS[code] for code in codes],
                orig_time=raw.info["meas_date"],
            )
        )
        return raw

    def _openneuro_file_paths(self, subject):
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        skipped = MISSING_TASKS.get(subject, set()) | TRUNCATED_TASKS.get(
            subject, set()
        )
        tasks = [task for task in TASKS if task not in skipped]
        files = build_bids_fnirs_file_paths(
            self._bids_subject(subject), None, [(task, None) for task in tasks]
        )
        return [
            "dataset_description.json",
            "participants.tsv",
            # The release has no optodes.json sidecar.
            *(file for file in files if not file.endswith("_optodes.json")),
        ]
