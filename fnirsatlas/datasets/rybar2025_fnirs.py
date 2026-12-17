"""Rybar2025 semantic imagery fNIRS dataset (OpenNeuro ds004514)."""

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

OPENNEURO_ID = "ds004514"
# Both montages share one OpenNeuro download cache.
DOWNLOAD_CODE = "Rybar2025Fnirs"
EVENTS = {"animal": 1, "tool": 2}
TASK = "nirs"
# Image cue, mask, blank screen and four 3 s mental tasks with 0.2 s gaps.
TRIAL_DURATION = 14.3
# Image onsets are at least 17.248 s apart. The baseline covers the 1-2 s
# fixation cross.
INTERVAL = [-2, 15]
PARADIGM = "fnirsSemanticImagery"
DOI = "10.1038/s41597-025-04967-0"
DATA_DOI = "10.18112/openneuro.ds004514.v1.1.2"
WAVELENGTHS_NM = [785.0, 830.0]
EXPERIMENT = ExperimentMetadata(
    paradigm=PARADIGM,
    task_type="semantic imagery",
    events=EVENTS,
    n_classes=len(EVENTS),
    class_labels=list(EVENTS),
    trial_duration=TRIAL_DURATION,
    stimulus_type="images",
    stimulus_modalities=["visual"],
    primary_modality="visual",
    synchronicity="synchronous",
    mode="offline",
)
DOCUMENTATION = DocumentationMetadata(
    doi=DOI,
    investigators=["Milan Rybář", "Riccardo Poli", "Ian Daly"],
    institution="University of Essex",
    country="GB",
    repository="OpenNeuro",
    data_url=f"https://doi.org/{DATA_DOI}",
    license="CC0",
    publication_year=2025,
)
# 15 blocks of 12 concepts. Familiarization blocks are not in the source events.
DATA_STRUCTURE = DataStructureMetadata(
    n_trials=180,
    n_trials_per_class={label: 90 for label in EVENTS},
    trials_context="per subject",
)
EXTERNAL_LINKS = {
    "jne_paper": "https://doi.org/10.1088/1741-2552/abf2e5",
    "corrigendum": "https://doi.org/10.1088/1741-2552/ad417b",
}


def _metadata(
    sfreq: float,
    n_pairs: int,
    n_sources: int,
    participants: ParticipantMetadata,
) -> DatasetMetadata:
    """METADATA of one montage."""
    return DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=sfreq,
            channel_types={"fnirs_cw_amplitude": len(WAVELENGTHS_NM) * n_pairs},
            hardware="NIRx NIRScoutXP",
            # PowerLineFrequency of the BIDS sidecars.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=WAVELENGTHS_NM,
            n_sources=n_sources,
            n_detectors=4,
            n_short_channels=0,
            # Template positions in the SNIRF files, identical for all subjects of
            # a montage.
            sensor_positions="3d",
            # BioSemi EEG with GSR1 and Resp channels, per the OpenNeuro README.
            other_modalities=["EEG", "GSR", "respiration"],
        ),
        participants=participants,
        experiment=EXPERIMENT,
        documentation=DOCUMENTATION,
        data_structure=DATA_STRUCTURE,
        file_format="BIDS SNIRF",
        external_links=EXTERNAL_LINKS,
    )


class _Rybar2025Fnirs(BaseBIDSFNIRSDataset):
    """Imagined animals versus tools, one event per concept trial.

    Subjects used one of two optode montages with different channel counts,
    so each montage is its own dataset. Both share one OpenNeuro dataset.
    """

    code = ""
    _subjects = ()
    _bids_subject_format = "{:02d}"
    _bids_task = TASK

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=list(self._subjects),
            sessions_per_subject=1,
            events=EVENTS,
            code=self.code,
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
                DOWNLOAD_CODE,
                path,
                self._openneuro_file_paths(subject),
                force_update,
            )
        )

    def _load_raw(self, bids_path, subject):
        raw = super()._load_raw(bids_path, subject)

        # The SNIRF stim only has numeric trigger codes, so use the BIDS events.
        # Each concept trial starts with an "animal_image" or "tool_image" cue,
        # followed by the four mental tasks about that concept. The cue onset
        # marks the trial, and the 1-2 s fixation cross before it is the
        # baseline. The per-task events are 3.2 s apart, too close to separate
        # their hemodynamic responses by epoching.
        events = self._read_bids_events(bids_path)
        cues = events[events["trial_type"].str.endswith("_image")]
        labels = cues["trial_type"].str.removesuffix("_image")
        unknown = set(labels) - EVENTS.keys()
        if unknown:
            raise ValueError(f"Unknown Rybar2025Fnirs categories: {sorted(unknown)}")
        raw.set_annotations(
            mne.Annotations(
                cues["onset"],
                TRIAL_DURATION,
                labels,
                orig_time=raw.info["meas_date"],
            )
        )
        return raw

    def _openneuro_file_paths(self, subject):
        files = build_bids_fnirs_file_paths(
            self._bids_subject(subject), None, [(TASK, None)]
        )
        # The source dataset has no optodes.json sidecar.
        files = [file for file in files if not file.endswith("_optodes.json")]
        return [
            "dataset_description.json",
            "participants.json",
            "participants.tsv",
            *files,
        ]


class Rybar2025FnirsFrontal(_Rybar2025Fnirs):
    """Rybar2025 semantic imagery dataset, left frontal montage.

    Subjects saw an image of an animal or a tool, then silently named it and
    imagined its appearance, sound and touch, 3 s each [1]_ [2]_ [3]_. Subjects 1-6
    used this montage.

    Notes
    -----
    Not in the default benchmark: no decodable signal.
    The authors excluded subject 5 from their fNIRS analysis because most
    channels failed the scalp coupling index check. Subjects 2-12 saw the same
    order of concepts and mental tasks.

    References
    ----------
    .. [1] Rybář, M., Poli, R., & Daly, I. (2025). Simultaneous EEG and fNIRS
           recordings for semantic decoding of imagined animals and tools.
           Scientific Data, 12, 613.
    .. [2] Rybář, M., Poli, R., & Daly, I. (2021). Decoding of semantic
           categories of imagined concepts of animals and tools in fNIRS.
           Journal of Neural Engineering, 18(4), 046035.
    .. [3] Rybář, M., Poli, R., & Daly, I. (2024). Corrigendum: Decoding of
           semantic categories of imagined concepts of animals and tools in
           fNIRS. Journal of Neural Engineering, 21(2), 029501.
    """

    METADATA = _metadata(
        sfreq=7.8125,
        n_pairs=14,
        n_sources=8,
        # Table 1 of [1]. Population standard deviation, as in [1].
        participants=ParticipantMetadata(
            n_subjects=6,
            gender={"female": 5, "male": 1},
            handedness={"right": 6},
            age_mean=34.33,
            age_std=13.26,
            age_min=21.0,
            age_max=57.0,
        ),
    )
    code = "Rybar2025FnirsFrontal"
    _subjects = tuple(range(1, 7))


class Rybar2025FnirsTemporal(_Rybar2025Fnirs):
    """Rybar2025 semantic imagery dataset, left temporo-parietal montage.

    Subjects saw an image of an animal or a tool, then silently named it and
    imagined its appearance, sound and touch, 3 s each [1]_ [2]_ [3]_. Subjects 7-12
    used this montage.

    Notes
    -----
    Not in the default benchmark: no decodable signal.
    The authors excluded subject 12 from their fNIRS analysis because most
    channels failed the scalp coupling index check. Subjects 2-12 saw the same
    order of concepts and mental tasks.

    References
    ----------
    .. [1] Rybář, M., Poli, R., & Daly, I. (2025). Simultaneous EEG and fNIRS
           recordings for semantic decoding of imagined animals and tools.
           Scientific Data, 12, 613.
    .. [2] Rybář, M., Poli, R., & Daly, I. (2021). Decoding of semantic
           categories of imagined concepts of animals and tools in fNIRS.
           Journal of Neural Engineering, 18(4), 046035.
    .. [3] Rybář, M., Poli, R., & Daly, I. (2024). Corrigendum: Decoding of
           semantic categories of imagined concepts of animals and tools in
           fNIRS. Journal of Neural Engineering, 21(2), 029501.
    """

    METADATA = _metadata(
        # SamplingFrequency of the BIDS sidecars.
        sfreq=1000 / 112,
        n_pairs=11,
        n_sources=7,
        # Table 1 of [1]. Population standard deviation, as in [1].
        participants=ParticipantMetadata(
            n_subjects=6,
            gender={"female": 4, "male": 2},
            handedness={"right": 6},
            age_mean=31.17,
            age_std=9.26,
            age_min=20.0,
            age_max=50.0,
        ),
    )
    code = "Rybar2025FnirsTemporal"
    _subjects = tuple(range(7, 13))
