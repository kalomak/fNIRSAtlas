"""Guerin2023 paced circle-drawing and stepping fNIRS dataset (Zenodo)."""

import shutil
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

from .base import BaseFNIRSDataset
from .metadata import FnirsAcquisitionMetadata
from .utils import extract_archive, paired_fnirs_channel_order

URL = "https://zenodo.org/api/records/5147920/files/nirs_data.zip/content"
CODE = "Guerin2023FnirsME"
DOI = "10.1111/psyp.14226"
PARADIGM = "fnirsMotorExecution"
DATA_DOI = "10.5281/zenodo.5147920"
# The SNIRF time step is 0.22 s. The paper states 2.27 Hz.
SFREQ = 1 / 0.22
N_PAIRS = 43
WAVELENGTHS = [780.0, 805.0, 830.0]
TRIAL_DURATION = 40.0
# Source files S301 to S326. The paper's HR-visibility and headset-shift
# exclusions are not identified in the release, so all recordings are kept.
SUBJECTS = list(range(1, 27))
# File suffix of each task recording and its label.
TASKS = {"CD": "drawing", "WK": "walking"}
# SNIRF stim codes 5, 7 and 8 mark trial onsets at 1200, 600 and 300 ms
# metronome periods, matched to the released walking orders in
# cond_walking.R. Code 3 marks every trial end.
TEMPI = {"5": "1200ms", "7": "600ms", "8": "300ms"}
END_CODE = "3"
N_TRIALS = 9
EVENTS = {
    "drawing/1200ms": 1,
    "drawing/600ms": 2,
    "drawing/300ms": 3,
    "walking/1200ms": 4,
    "walking/600ms": 5,
    "walking/300ms": 6,
}


class Guerin2023FnirsME(BaseFNIRSDataset):
    """Guerin et al. 2023 paced circle-drawing and stepping dataset.

    Subjects drew circles with the upper limb or stepped on the spot in sync
    with an auditory metronome at 300, 600 or 1200 ms periods. Each recording
    has 3 blocks of 3 same-tempo 40 s trials in random tempo order, separated
    by 25 to 35 s of unmarked rest [1]_.

    Notes
    -----
    Recording-only. Drawing and walking are in separate recordings, so their
    contrast is confounded with recording-level differences, and same-tempo
    trials are blocked. The paper excludes 9 subjects whose cardiac pulse is
    not visible in the signal and 1 with a headset shift, but the release does
    not identify them, so all 26 are kept. The SNIRF probe is a nominal 14
    source, 15 detector grid with 3 occipital optodes that conflicts with the
    paper's frontal and motor montage, so positions are approximate.
    Annotation durations are the source trial lengths, 38.5-60 s.

    References
    ----------
    .. [1] Guérin, S. M. R., Vincent, M. A., & Delevoye-Turrell, Y. N. (2023).
           Effects of motor pacing on frontal-hemodynamic responses during
           continuous upper-limb and whole-body movements. Psychophysiology,
           60(5), e14226.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_cw_amplitude": len(WAVELENGTHS) * N_PAIRS},
            # Acquired with the LabNIRS software.
            hardware="Shimadzu FOIRE-3000/16",
            # Recorded in Lille, France.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=WAVELENGTHS,
            # SNIRF probe. The paper's montage has 11 sources, 11 detectors and
            # 18 channels, with no released mapping to the probe.
            n_sources=14,
            n_detectors=15,
            n_short_channels=0,
            # SNIRF probe positions, a nominal grid.
            sensor_positions="3d",
            # Separate Zenodo archives. The SNIRF aux channel is all zeros.
            other_modalities=["motion capture"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            age_mean=26.0,
            age_std=4.2,
            age_min=18.0,
            age_max=35.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="paced circle drawing and stepping",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=TRIAL_DURATION,
            stimulus_type="auditory metronome",
            stimulus_modalities=["auditory"],
            primary_modality="auditory",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Ségolène M. R. Guérin",
                "Marion A. Vincent",
                "Yvonne N. Delevoye-Turrell",
            ],
            institution="University of Lille",
            country="FR",
            repository="Zenodo",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC BY 4.0",
            publication_year=2023,
        ),
        data_structure=DataStructureMetadata(
            n_trials=len(TASKS) * N_TRIALS,
            n_trials_per_class={label: N_TRIALS // len(TEMPI) for label in EVENTS},
            trials_context="per subject",
        ),
        runs_per_session=len(TASKS),
        file_format="SNIRF",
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

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the subject's drawing and walking SNIRF paths."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        root = self._download_data(path, force_update, verbose)
        return [root / _file_name(subject, task) for task in TASKS]

    def _get_single_subject_data(self, subject):
        sessions = {}
        for run, (source, label) in enumerate(
            zip(self.data_path(subject), TASKS.values(), strict=True)
        ):
            raw = mne.io.read_raw_snirf(source, preload=True, verbose=False)
            raw.reorder_channels(paired_fnirs_channel_order(raw.ch_names))
            raw.set_annotations(_task_annotations(raw.annotations, label, source))
            self._add_run(sessions, "0fnirs", self._standardize_raw(raw), str(run))
        return sessions

    def _download_data(self, path, force_update, verbose):
        extract_dir = (
            Path(dl.get_dataset_path(CODE, path)) / f"MNE-{CODE.lower()}-data" / "data"
        )
        marker = extract_dir / ".extracted"
        if marker.is_file() and not force_update:
            return extract_dir
        archive_path = Path(
            dl.data_dl(URL, CODE, path, force_update, verbose, fname="nirs_data.zip")
        )
        if extract_dir.is_dir():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True)
        extract_archive(archive_path, extract_dir)
        expected = [_file_name(s, task) for s in SUBJECTS for task in TASKS]
        missing = [name for name in expected if not (extract_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Guerin2023 archive is missing {missing[0]}")
        marker.touch()
        return extract_dir


def _file_name(subject, task):
    return f"S{300 + subject}{task}_run01.snirf"


def _task_annotations(source, task, path):
    # The SNIRF has each stim group twice (stim3 and stim03), so onsets are
    # deduplicated. Codes 6 and 9 mark a single pre-task event and are ignored.
    trials = sorted(
        {
            (a["onset"], TEMPI[a["description"]])
            for a in source
            if a["description"] in TEMPI
        }
    )
    ends = np.unique([a["onset"] for a in source if a["description"] == END_CODE])
    if len(trials) != N_TRIALS or len(ends) != N_TRIALS:
        raise ValueError(
            f"Expected {N_TRIALS} Guerin2023 trial onsets and ends, found "
            f"{len(trials)} and {len(ends)}: {path}"
        )
    onsets = np.array([onset for onset, _ in trials])
    # Every trial must end before the next one starts.
    if not (onsets < ends).all() or not (ends[:-1] < onsets[1:]).all():
        raise ValueError(f"Guerin2023 trial onsets and ends interleave: {path}")
    return mne.Annotations(
        onsets, ends - onsets, [f"{task}/{tempo}" for _, tempo in trials]
    )
