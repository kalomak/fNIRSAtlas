"""Feng2026 MIND unilateral upper-limb motor-imagery fNIRS dataset (ScienceDB)."""

import re
from itertools import pairwise
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import requests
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

CODE = "Feng2026FnirsMI"
DOI = "10.1038/s41597-026-07807-x"
DATA_DOI = "10.57760/sciencedb.34326"
PARADIGM = "fnirsMotorImagery"
DATASET_ID = "d0f67f38c5bc4416bdcce619f33e57da"
LIST_URL = (
    "https://www.scidb.cn/api/gin-sdb-filetree/public/file/childrenFileListByPath"
)
DOWNLOAD_URL = "https://china.scidb.cn/download?fileId={}"
SOURCE_ROOT = "/V1/Dataset raw"
OPTICAL_FILE = "Optical.txt"
# Recording dates (MMDD) and the number of participants recorded on each.
# Subjects are numbered 1-30 in this order.
DATES = {
    "0926": 3,
    "0927": 3,
    "0928": 3,
    "0929": 3,
    "1004": 3,
    "1006": 3,
    "1007": 2,
    "1013": 3,
    "1017": 2,
    "1019": 3,
    "1020": 2,
}
SUBJECT_SOURCES = [
    (date, participant)
    for date, count in DATES.items()
    for participant in range(1, count + 1)
]
SUBJECTS = list(range(1, len(SUBJECT_SOURCES) + 1))
# The device did not record trigger codes on these dates. The authors placed
# events from experimenter keypresses and published them as mrk_time.
MANUAL_EVENT_DATES = {"0927", "0928", "1004", "1020"}
BLOCKS = ["01", "02", "03"]
BLOCK_EXCEPTIONS = {
    # Block 2 was split into two recordings by a device crash.
    ("0928", 1): ["01", "02_1", "02_2", "03"],
    # Block 2 is corrupted and was discarded by the authors.
    ("1004", 1): ["01", "03"],
    # Block 3 was exported as total hemoglobin only, without absorbance.
    ("1006", 3): ["01", "02"],
}
EVENTS = {
    "left_to_right": 4,
    "top_to_bottom": 5,
    "upper_left_to_lower_right": 6,
    "upper_right_to_lower_left": 7,
}
EVENT_NAMES = {code: name for name, code in EVENTS.items()}
TRIAL_DURATION = 10
# Sampling interval of the LABNIRS export is 0.021 s.
SFREQ = 1 / 0.021
N_CHANNELS = 51
# Each channel has 6 series (oxyHb, deoxyHb, totalHb, Abs780nm, Abs805nm,
# Abs830nm) after the Time, Task, Mark and Count columns.
N_SERIES = 6
N_LEADING_COLUMNS = 4
# Offset of Abs780nm within a channel's series.
ABSORBANCE_OFFSET = 3
WAVELENGTHS = [780, 805, 830]
N_HEADER_LINES = 35
# (source, detector) of each channel, in recording order, as numbered in
# Optical.txt. Optical.txt lists channel 25 as S8-D10 (71 mm apart), but its
# channel position lies between S10 and D8, as in the recording headers.
CHANNEL_PAIRS = [
    (1, 1), (2, 1), (1, 2), (3, 1), (2, 3), (3, 2), (3, 3), (4, 2), (3, 4),
    (5, 3), (4, 4), (5, 4), (4, 5), (6, 4), (5, 6), (6, 5), (6, 6), (7, 7),
    (8, 7), (7, 8), (9, 7), (8, 9), (9, 8), (9, 9), (10, 8), (9, 10), (11, 9),
    (10, 10), (11, 10), (10, 11), (12, 10), (11, 12), (12, 11), (12, 12),
    (13, 13), (14, 13), (13, 14), (15, 13), (14, 15), (15, 14), (15, 15),
    (16, 14), (15, 16), (17, 15), (16, 16), (17, 16), (16, 17), (18, 16),
    (17, 18), (18, 17), (18, 18),
]  # fmt: skip
# Recording headers label sources by device port. All headers call source 12
# port 20. From 0929 on, headers also swap sources 1 and 10 and sources 8 and
# 11, which would put e.g. channel 1 across the head. The channel positions
# are the same, so channels are identified by their index.
HEADER_SOURCE_RENAMES = [
    {20: 12},
    {20: 12, 1: 10, 10: 1, 8: 11, 11: 8},
]
# Onsets are at least 26.838 s apart.
INTERVAL = [-2, 24.8]


class Feng2026FnirsMI(BaseFNIRSDataset):
    """Feng2026 four-direction right upper-limb motor imagery (MIND).

    Imagery of right-arm movement left to right, top to bottom, upper left to
    lower right or upper right to lower left, 10 s after a 2 s arrow and
    sound cue, followed by 15 s of fixation, with simultaneous EEG [1]_.

    Notes
    -----
    Block 2 of subject 13 is corrupted and was discarded by the authors.
    Block 3 of subject 18 has no absorbance export and is excluded.
    A device crash split block 2 of subject 7 into two recordings, so subject 7
    has 4 runs.
    On 0927, 0928, 1004 and 1020 (subjects 4-9, 13-15, 29-30) the device
    recorded no triggers. Onsets are the authors' ``mrk_time`` values,
    interpolated from experimenter keypresses, and drift up to 3.6 s from
    the EEG triggers.
    Within a block, the straight classes and the diagonal classes are
    presented in separate halves, so the class pair is tied to the block half.
    In 86 of 89 recordings over 50% of channels have a scalp coupling index
    of at most 0.5.

    References
    ----------
    .. [1] Feng, L., Xu, B., Zhang, H., Lin, B., Deng, Z., Tao, S., Liu, C.,
           Jia, S., Duan, L., & Jia, Z. (2026). A Multimodal fNIRS-EEG Dataset
           for Unilateral Limb Motor Imagery. Scientific Data, 13, 1159.
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"fnirs_od": N_CHANNELS * len(WAVELENGTHS)},
            hardware="Shimadzu LABNIRS",
            # Recorded in Beijing, CN. The authors notch-filter EEG at 50 Hz.
            line_freq=50.0,
            montage="custom",
            wavelengths_nm=[float(w) for w in WAVELENGTHS],
            n_sources=18,
            n_detectors=18,
            n_short_channels=0,
            # Optode positions from the dataset's Optical.txt.
            sensor_positions="3d",
            other_modalities=["EEG"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            gender={"male": 18, "female": 12},
            handedness={"right": 28, "ambidextrous": 2},
            age_mean=21.4,
            age_std=1.8,
            age_min=19.0,
            age_max=25.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="right upper-limb directional motor imagery",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=float(TRIAL_DURATION),
            stimulus_type="directional arrow",
            stimulus_modalities=["visual", "auditory"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Lufeng Feng",
                "Baomin Xu",
                "Haoran Zhang",
                "Bihai Lin",
                "Zuxuan Deng",
                "Sidi Tao",
                "Chenyu Liu",
                "Shifan Jia",
                "Li Duan",
                "Ziyu Jia",
            ],
            institution="Beijing Jiaotong University",
            country="CN",
            repository="Science Data Bank",
            data_url=f"https://doi.org/{DATA_DOI}",
            license="CC BY-NC 4.0",
            publication_year=2026,
        ),
        data_structure=DataStructureMetadata(
            # Subjects 13 and 18 have 80 trials, 20 per class.
            n_trials=120,
            n_trials_per_class={label: 30 for label in EVENTS},
            trials_context="per subject",
        ),
        runs_per_session=len(BLOCKS),
        file_format="Shimadzu LABNIRS TXT",
        # Within-subject four-class shrinkage LDA on HbO/HbR mean and slope of
        # the best 3 s window, 5-fold cross-validation.
        performance={"accuracy_percent": 33.39, "accuracy_std": 2.93},
    )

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

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the local block recordings of one subject, downloading them.

        Returns
        -------
        paths : list of Path
            One LABNIRS ``.TXT`` export per block, in recording order.
        """
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        files = [OPTICAL_FILE, *_subject_files(subject)]
        _download_files(files, path, force_update, verbose)
        return [_root(path) / _txt_file(subject, block) for block in _blocks(subject)]

    def _get_single_subject_data(self, subject):
        txt_paths = self.data_path(subject)
        montage = _read_montage(_root() / OPTICAL_FILE)
        runs = {}
        for index, (block, txt_path) in enumerate(
            zip(_blocks(subject), txt_paths, strict=True)
        ):
            data, task = _read_txt(txt_path)
            raw = self._make_raw(
                data,
                [f"S{s}_D{d} {w}" for s, d in CHANNEL_PAIRS for w in WAVELENGTHS],
                "fnirs_od",
                SFREQ,
            )
            # Wavelengths must be set before MNE accepts an fNIRS montage.
            self._populate_fnirs_metadata(raw).set_montage(montage)
            onsets, codes = _block_events(subject, block, task)
            raw.set_annotations(
                mne.Annotations(
                    onsets, TRIAL_DURATION, [EVENT_NAMES[code] for code in codes]
                )
            )
            runs[str(index)] = self._standardize_raw(raw)
        return {"0": runs}


def _root(path=None):
    return Path(dl.get_dataset_path(CODE, path)) / f"MNE-{CODE.lower()}-data"


def _blocks(subject):
    return BLOCK_EXCEPTIONS.get(SUBJECT_SOURCES[subject - 1], BLOCKS)


def _is_manual(subject):
    return SUBJECT_SOURCES[subject - 1][0] in MANUAL_EVENT_DATES


def _subject_files(subject):
    files = [_txt_file(subject, block) for block in _blocks(subject)]
    if _is_manual(subject):
        files += list(
            dict.fromkeys(_manual_event_file(subject, b) for b in _blocks(subject))
        )
    return files


def _txt_file(subject, block):
    # Files are named <date>-<participant index from 0><block>, e.g. 0926-101
    # for the second participant's first block.
    date, participant = SUBJECT_SOURCES[subject - 1]
    return f"{date}/fNIRS/{date}-{participant - 1}{block}.TXT"


def _manual_event_file(subject, block):
    # One file holds all blocks of a participant. The split block 2 of 0928
    # participant 1 has one file per part, e.g. Subject_1_events_002_1.csv.
    date, participant = SUBJECT_SOURCES[subject - 1]
    suffix = f"_0{block}" if "_" in block else ""
    return f"NIRS Event/{date}/Subject_{participant}_events{suffix}.csv"


def _block_events(subject, block, task):
    """Return motor-imagery onsets (s) and source codes of one block."""
    if _is_manual(subject):
        event_file = _manual_event_file(subject, block)
        # Blocks sharing a file are stored in recording order.
        sharing = [
            other
            for other in _blocks(subject)
            if _manual_event_file(subject, other) == event_file
        ]
        segments = _read_manual_events(_root() / event_file)
        if len(segments) != len(sharing):
            raise ValueError(f"Expected {len(sharing)} blocks in {event_file}")
        onsets, codes = segments[sharing.index(block)]
    else:
        # The device writes the trigger code into the Task column for one
        # sample at each event onset and 0 elsewhere.
        (samples,) = np.nonzero(task)
        onsets, codes = samples / SFREQ, task[samples]
    keep = np.isin(codes, list(EVENTS.values()))
    return onsets[keep], codes[keep]


def _read_manual_events(path):
    """Split a manual event file into per-block (onsets, codes) segments."""
    events = pd.read_csv(path, usecols=["Description", "mrk_time"])
    onsets = events["mrk_time"].to_numpy(float)
    codes = events["Description"].to_numpy(int)
    # mrk_time is relative to each block recording, so it restarts per block.
    bounds = [0, *(np.flatnonzero(np.diff(onsets) < 0) + 1), len(onsets)]
    return [(onsets[start:stop], codes[start:stop]) for start, stop in pairwise(bounds)]


def _read_txt(path):
    """Read optical density and the trigger column of a LABNIRS text export.

    Returns
    -------
    data : np.ndarray, shape (N_CHANNELS * 3, n_times)
        Optical density (natural log) per channel and wavelength, relative to
        its recording mean, in CHANNEL_PAIRS order.
    task : np.ndarray of int, shape (n_times,)
        Device trigger code per sample.
    """
    with open(path) as handle:
        header = [next(handle) for _ in range(N_HEADER_LINES)]
    # Header line 31 names the exported series, line 33 the channel pairs.
    if "Hb&abs" not in header[30]:
        raise ValueError(f"Feng2026 recording lacks absorbance: {path}")
    header_pairs = re.findall(r"\((\d+),(\d+)\)", header[32])
    if not any(
        [(renames.get(int(s), int(s)), int(d)) for s, d in header_pairs]
        == CHANNEL_PAIRS
        for renames in HEADER_SOURCE_RENAMES
    ):
        raise ValueError(f"Unexpected Feng2026 channel pairs in {path}")
    absorbance = [
        N_LEADING_COLUMNS + N_SERIES * ch + ABSORBANCE_OFFSET + index
        for ch in range(N_CHANNELS)
        for index in range(len(WAVELENGTHS))
    ]
    # Only Task and absorbance columns are read. The Mark column holds "0Z" in
    # its first row, which is not numeric.
    table = pd.read_csv(
        path, sep="\t", header=None, skiprows=N_HEADER_LINES, usecols=[1, *absorbance]
    )
    if table.isna().any().any():
        raise ValueError(f"Missing values in Feng2026 recording {path}")
    # Absorbance is log10 attenuation. MNE optical density is natural-log
    # attenuation relative to the mean.
    data = table[absorbance].to_numpy(float).T * np.log(10)
    return data - data.mean(axis=1, keepdims=True), table[1].to_numpy(int)


def _read_montage(path):
    """Return the montage of Optical.txt.

    Optical.txt lists 18 transmitter (T, source) and receiver (R, detector)
    positions in m. The authors plot these positions in MNE's head frame
    after negating x and y, so the same transform is applied here.
    """
    rows = [line.split("\t") for line in Path(path).read_text().splitlines()]
    flip = np.array([-1.0, -1.0, 1.0])
    ch_pos = {}
    for row in rows[2:20]:
        ch_pos[f"S{row[0]}"] = flip * np.array(row[1:4], float)
        ch_pos[f"D{row[0]}"] = flip * np.array(row[4:7], float)
    # The file has no fiducials, and MNE's fNIRS montage assignment misplaces
    # the last optodes of a montage without them. Fiducials are placed where
    # the head frame stays unchanged.
    return mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        coord_frame="head",
        nasion=[0.0, 0.1, 0.0],
        lpa=[-0.1, 0.0, 0.0],
        rpa=[0.1, 0.0, 0.0],
    )


def _download_files(files, path, force_update, verbose):
    """Download missing source files into the dataset root.

    ScienceDB serves files by ID, so IDs are looked up per folder with the
    public file-tree API.
    """
    root = _root(path)
    folders = {}
    for file in files:
        if (root / file).is_file() and not force_update:
            continue
        folder, name = f"{SOURCE_ROOT}/{file}".rsplit("/", 1)
        if folder not in folders:
            folders[folder] = _list_folder(folder)
        dl.data_dl(
            DOWNLOAD_URL.format(folders[folder][name]),
            CODE,
            path,
            force_update,
            verbose,
            fname=file,
        )


def _list_folder(folder):
    """Return {file name: file ID} of one ScienceDB folder."""
    page_size = 100
    response = requests.post(
        LIST_URL,
        json={
            "dataSetId": DATASET_ID,
            "version": "V1",
            "path": folder,
            "lastIndex": 0,
            "pageSize": page_size,
        },
        timeout=60,
    )
    response.raise_for_status()
    entries = response.json()["data"]
    if not entries or len(entries) == page_size:
        raise ValueError(f"Unexpected ScienceDB listing of {folder}")
    return {entry["fileName"]: entry["id"] for entry in entries}
