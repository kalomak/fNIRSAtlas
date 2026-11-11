"""Ning2024 fNIRS spatial-attention dataset (OpenNeuro ds004830)."""

import re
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

OPENNEURO_ID = "ds004830"
MONTAGE_PATH = Path(__file__).parent / "montages" / "ning2024_montage_3d.json"
SUBJECTS = [8, 12, 13, 14, 15, 16, 19, 21, 22, 23, 24, 25]
EVENTS = {"left": 1, "right": 2, "center": 3}
TASK = "overt"
# Subject 8 was recorded in 3 runs, all others in 1.
RUNS = {8: ["01", "02", "03"]}
# Subject 8 wore a larger probe: the standard 12-source, 23-detector layout
# plus sources S13-S14 and detectors D16-D17 and D26-D29. Its detectors
# D18-D25 sit at the positions of standard detectors D16-D23.
SUB08_EXTRA_SOURCES = {13, 14}
SUB08_EXTRA_DETECTORS = {16, 17, 26, 27, 28, 29}
SUB08_DETECTORS = {detector: detector - 2 for detector in range(18, 26)}
# Selected events are at least 22.88 s apart in the source data.
INTERVAL = [-2, 20.8]
SFREQ = 50.0
PARADIGM = "fnirsSpatialAttention"
DOI = "10.3389/fnhum.2024.1329086"
DATA_DOI = "10.18112/openneuro.ds004830.v2.0.0"


class Ning2024FnirsAttention(BaseBIDSFNIRSDataset):
    """Ning2024 audiovisual spatial attention dataset.

    A 2 s audiovisual cue at the left, right or center monitor marked the
    target talker, followed by 3 s of three simultaneous talker videos [1]_.

    Notes
    -----
    The authors excluded subject 25 for behavioral correctness below 70 %,
    but it is kept. Subject 15's first event lacks a full pre-stimulus
    baseline and is dropped. Subject 8 wore a larger probe, reduced to the
    standard 36 source-detector pairs.

    References
    ----------
    .. [1] Ning, M., Duwadi, S., Yücel, M. A., Von Lühmann, A., Boas, D. A., &
           Sen, K. (2024). fNIRS dataset during complex scene analysis.
           Frontiers in Human Neuroscience, 18, 1329086.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": 72},
            hardware="TechEn CW6",
            # Recorded at Boston University, US.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[690.0, 830.0],
            # Standard probe. Subject 8's larger probe is reduced to it.
            n_sources=12,
            n_detectors=23,
            n_short_channels=6,
            # montage-toolkit positions, constructed from the planar AtlasViewer
            # layout in the SNIRF files, with patches anchored to 10-20 positions
            # read from Figure 2 of [1].
            sensor_positions="3d",
            # The SNIRF files hold 8 aux channels named aux1-aux8.
            other_modalities=["unlabelled aux"],
        ),
        participants=ParticipantMetadata(n_subjects=len(SUBJECTS)),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="audiovisual spatial attention",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            # 2 s cue and 3 s talker videos.
            trial_duration=5.0,
            stimulus_type="cross and tone cue, talker videos",
            stimulus_modalities=["auditory", "visual"],
            primary_modality="auditory",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Matthew Ning",
                "Sudan Duwadi",
                "Meryem A. Yücel",
                "Alexander von Lühmann",
                "David A. Boas",
                "Kamal Sen",
            ],
            institution="Boston University",
            country="US",
            repository="OpenNeuro",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC0",
            publication_year=2024,
        ),
        # Subject 15 has 89 trials.
        data_structure=DataStructureMetadata(
            n_trials=90,
            n_trials_per_class={label: 30 for label in EVENTS},
            trials_context="per subject",
        ),
        # Three-class shrinkage LDA on HbT area under the curve, 0-5 s window,
        # 10 repetitions of 5-fold nested cross-validation, 11 subjects.
        performance={"accuracy_percent": 45.0},
        file_format="BIDS SNIRF",
        external_links={
            "code": "https://github.com/NSNC-Lab/fNIRS_DecodingSpatialAttention"
        },
    )

    _bids_task = TASK
    _bids_subject_format = "{:02d}"

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=EVENTS,
            code="Ning2024FnirsAttention",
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
        if subject == 8:
            _to_standard_layout(raw)
        # The recording holds a 2D layout only, so optodes use the 3D montage.
        raw.set_montage(self._load_montage_from_json(MONTAGE_PATH)[0])
        events = self._read_bids_events(bids_path)
        # Source labels are capitalized (Left, Right, Center).
        labels = events["trial_type"].str.lower()
        unknown = set(labels) - EVENTS.keys()
        if unknown:
            raise ValueError(
                f"Unknown Ning2024FnirsAttention trial types: {sorted(unknown)}"
            )
        events = events.assign(trial_type=labels)
        # Subject 15's first event is at 0.1 s, before a full pre-stimulus
        # baseline, so it is dropped.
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

    def _openneuro_file_paths(self, subject):
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        runs = RUNS.get(subject, ["01"])
        files = build_bids_fnirs_file_paths(
            self._bids_subject(subject),
            None,
            [(TASK, run) for run in runs],
        )
        return [
            "dataset_description.json",
            "participants.tsv",
            *files,
        ]


def _to_standard_layout(raw):
    """Reduce subject 8's larger probe to the standard layout in place.

    Pooling subjects requires identical channels. Channels of the extra
    optodes are dropped and the remaining detectors are renumbered, which
    reproduces the standard channel names and order.
    """
    drop, rename = [], {}
    for name in raw.copy().pick("fnirs").ch_names:
        match = re.fullmatch(r"S(\d+)_D(\d+) (\d+)", name)
        if match is None:
            raise ValueError(f"Unexpected Ning2024FnirsAttention channel name: {name}")
        source, detector, wavelength = map(int, match.groups())
        if source in SUB08_EXTRA_SOURCES or detector in SUB08_EXTRA_DETECTORS:
            drop.append(name)
        elif detector in SUB08_DETECTORS:
            rename[name] = f"S{source}_D{SUB08_DETECTORS[detector]} {wavelength}"
    raw.drop_channels(drop)
    raw.rename_channels(rename)
