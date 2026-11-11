"""Anderson2025 sparse and high-density word-color Stroop datasets."""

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

SUBJECTS = list(range(1, 18))
EVENTS = {"WordCongruent": 1, "WordIncongruent": 2}
TASK = "WordStroop"
SESSION = "1"
RUN = "1"
PARADIGM = "fnirsStroop"
DOI = "10.1117/1.NPh.12.3.035010"
WAVELENGTHS_NM = [760.0, 850.0]
# Each 18 s block has six 3 s trials.
TRIAL_DURATION = 18.0
BLOCKS_PER_CLASS = 9
# The paper's HRF window, the 18 s block plus 5 s recovery. Onsets are at least
# 27.238 s (sparse) and 25.174 s (HD) apart.
INTERVAL = [-2, 23]
PARTICIPANTS = ParticipantMetadata(
    n_subjects=len(SUBJECTS),
    gender={"female": 8, "male": 9},
    # participants.tsv. The paper reports one subject's handedness as missing.
    handedness={"right": 15, "left": 2},
    age_mean=25.8,
    age_std=4.3,
    # participants.tsv.
    age_min=19.0,
    age_max=36.0,
)
EXPERIMENT = ExperimentMetadata(
    paradigm=PARADIGM,
    task_type="word-color Stroop",
    events=EVENTS,
    n_classes=len(EVENTS),
    class_labels=list(EVENTS),
    trial_duration=TRIAL_DURATION,
    stimulus_type="colored words",
    stimulus_modalities=["visual"],
    primary_modality="visual",
    synchronicity="synchronous",
    mode="offline",
)
# Subjects 1 and 2 have 6 blocks per class.
DATA_STRUCTURE = DataStructureMetadata(
    n_trials=len(EVENTS) * BLOCKS_PER_CLASS,
    n_trials_per_class={label: BLOCKS_PER_CLASS for label in EVENTS},
    trials_context="per subject",
)
EXTERNAL_LINKS = {
    "probe_designs": "https://openfnirs.org/hardware/ninjacap/",
    "paradigm_code": "https://github.com/andersonjessie/WordColorStroop",
}


def _metadata(
    openneuro_id: str,
    sfreq: float,
    n_pairs: int,
    n_systems: int,
    n_sources: int,
    n_detectors: int,
    n_short_channels: int,
) -> DatasetMetadata:
    """METADATA of one array."""
    return DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=sfreq,
            channel_types={"fnirs_cw_amplitude": len(WAVELENGTHS_NM) * n_pairs},
            hardware=f"NIRx NIRSport2 ({n_systems} cascaded 16x16)",
            # Recorded at Boston University, US.
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=WAVELENGTHS_NM,
            n_sources=n_sources,
            # Includes the 8 short-separation detectors.
            n_detectors=n_detectors,
            n_short_channels=n_short_channels,
            # AtlasViewer probe-design positions in the SNIRF files, identical for
            # all subjects.
            sensor_positions="3d",
            # SNIRF aux, one accelerometer and gyroscope per NIRSport2 system.
            other_modalities=["accelerometer", "gyroscope"],
        ),
        participants=PARTICIPANTS,
        experiment=EXPERIMENT,
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Jessica E. Anderson",
                "Laura B. Carlton",
                "Sreekanth Kura",
                "Walker J. O'Brien",
                "De'Ja Rogers",
                "Parisa Rahimi",
                "Parya Y. Farzam",
                "Muhammad H. Zaman",
                "David A. Boas",
                "Meryem A. Yücel",
            ],
            institution="Boston University",
            country="US",
            repository="OpenNeuro",
            data_url=f"https://doi.org/10.18112/openneuro.{openneuro_id}.v1.0.1",
            license="CC0",
            publication_year=2025,
        ),
        data_structure=DATA_STRUCTURE,
        file_format="BIDS SNIRF",
        external_links=EXTERNAL_LINKS,
    )


class _BaseAnderson2025Fnirs(BaseBIDSFNIRSDataset):
    """Anderson2025 word-color Stroop dataset base.

    Each subject did the task once with each array, so each array is its own
    dataset. OpenNeuro publishes them as separate datasets.
    """

    _bids_task = TASK
    _bids_session = SESSION
    _openneuro_id: str

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=EVENTS,
            code=type(self).__name__,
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
                self._openneuro_id,
                self.code,
                path,
                self._openneuro_file_paths(subject),
                force_update,
            )
        )

    def _load_raw(self, bids_path, subject):
        raw = super()._load_raw(bids_path, subject)
        # SNIRF stimulus groups are named "1"/"2" in most files, and some files
        # store every group twice. Use the labelled BIDS events instead. Their
        # onsets match the SNIRF stimuli.
        events = self._read_bids_events(bids_path)
        unknown = set(events["trial_type"]) - EVENTS.keys()
        if unknown:
            raise ValueError(f"Unknown {self.code} trial types: {sorted(unknown)}")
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
        files = build_bids_fnirs_file_paths(
            self._bids_subject(subject), SESSION, [(TASK, RUN)], include_sessions=True
        )
        return [
            "dataset_description.json",
            "participants.json",
            "participants.tsv",
            *files,
        ]


class Anderson2025FnirsSparse(_BaseAnderson2025Fnirs):
    """Anderson2025 word-color Stroop dataset, sparse prefrontal array.

    Blocks of six 3 s congruent or incongruent word-color Stroop trials,
    followed by 10-15 s jittered rest [1]_. The array has 52 pairs at 30 mm.

    Notes
    -----
    The paper's manual block rejection is not applied. Subjects 1 and 2 have 12
    blocks instead of 18.

    References
    ----------
    .. [1] Anderson, J. E., Carlton, L. B., Kura, S., O'Brien, W. J., Rogers,
           D., Rahimi, P., Farzam, P. Y., Zaman, M. H., Boas, D. A., & Yücel,
           M. A. (2025). High-density multidistance fNIRS enhances detection of
           brain activity during a word-color Stroop task. Neurophotonics,
           12(3), 035010.
    """

    _openneuro_id = "ds006459"
    METADATA = _metadata(
        openneuro_id=_openneuro_id,
        sfreq=24.4140625,
        n_pairs=60,
        n_systems=2,
        n_sources=17,
        n_detectors=24,
        # 8 mm pairs.
        n_short_channels=8,
    )


class Anderson2025FnirsHD(_BaseAnderson2025Fnirs):
    """Anderson2025 word-color Stroop dataset, high-density prefrontal array.

    Blocks of six 3 s congruent or incongruent word-color Stroop trials,
    followed by 10-15 s jittered rest [1]_. The array has 112 pairs at 19 mm
    and 94 at 33 mm.

    Notes
    -----
    The paper's manual block rejection is not applied. Subjects 1 and 2 have 12
    blocks instead of 18. Pair ``S5_D5``, 19 mm by design, is 14.9 mm in the
    file positions, so short-channel removal at 1.5 cm drops it.

    References
    ----------
    .. [1] Anderson, J. E., Carlton, L. B., Kura, S., O'Brien, W. J., Rogers,
           D., Rahimi, P., Farzam, P. Y., Zaman, M. H., Boas, D. A., & Yücel,
           M. A. (2025). High-density multidistance fNIRS enhances detection of
           brain activity during a word-color Stroop task. Neurophotonics,
           12(3), 035010.
    """

    _openneuro_id = "ds006460"
    METADATA = _metadata(
        openneuro_id=_openneuro_id,
        sfreq=17.438616071428573,
        n_pairs=214,
        n_systems=4,
        n_sources=25,
        n_detectors=66,
        # 8 mm pairs. S5_D5, 19 mm by design, is 14.9 mm in the file positions.
        n_short_channels=8,
    )
