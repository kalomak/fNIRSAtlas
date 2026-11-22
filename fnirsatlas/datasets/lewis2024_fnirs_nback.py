"""Lewis 2024 visuospatial n-back fNIRS datasets of younger and older adults."""

import warnings
from pathlib import Path
from typing import ClassVar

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

from ..evaluations import WithinSessionEvaluation
from .base import BaseFNIRSDataset
from .metadata import FnirsAcquisitionMetadata
from .preprocessing import _crop_leading_clipped_samples
from .utils import (
    deduplicate_annotations,
    paired_fnirs_channel_order,
    snap_raw_sfreq,
)

DOWNLOAD_CODE = "Lewis2024Fnirs"
BASE_URL = "https://ndownloader.figshare.com/files"
MONTAGE_PATH = Path(__file__).parent / "montages" / "lewis2024_montage_3d.json"
DOI = "10.6084/m9.figshare.34810179"
THESIS_URL = (
    "https://tru.arcabc.ca/_flysystem/repo-bin/2025-06/"
    "JaidaLewis%20Honours%20Thesis%20May2024.pdf"
)
LOADS = (1, 2, 3)
# figshare file ids of the 1-, 2- and 3-back SNIRF files, keyed by the source
# participant number. From the figshare record's folder structure. Participant
# 337 is left out because its 2-back and 3-back files hold the same recording.
FILE_IDS = {
    301: (70742829, 70742937, 70742727),
    302: (70742772, 70742889, 70742643),
    303: (70742742, 70742862, 70742634),
    304: (70742745, 70742859, 70742655),
    305: (70742823, 70742913, 70742637),
    306: (70742820, 70742979, 70742724),
    307: (70742799, 70742919, 70742730),
    308: (70742778, 70742934, 70742739),
    309: (70742814, 70742922, 70742736),
    310: (70742865, 70742928, 70742802),
    311: (70742769, 70742898, 70742715),
    312: (70742880, 70742946, 70742781),
    315: (70742835, 70742940, 70742748),
    316: (70742754, 70742907, 70742712),
    317: (70742784, 70742925, 70742811),
    318: (70742775, 70742895, 70742661),
    320: (70742805, 70742910, 70742676),
    321: (70742505, 70742628, 70742415),
    323: (70742556, 70742670, 70742466),
    325: (70742595, 70742649, 70742463),
    326: (70742526, 70742601, 70742418),
    327: (70742472, 70742538, 70742430),
    328: (70742490, 70742565, 70742445),
    329: (70742496, 70742604, 70742424),
    331: (70742574, 70742631, 70742454),
    332: (70742469, 70742529, 70742403),
    333: (70742502, 70742583, 70742439),
    334: (70742481, 70742592, 70742406),
    335: (70742460, 70742517, 70742409),
    336: (70742511, 70742664, 70742451),
    338: (70742586, 70742619, 70742640),
    339: (70742598, 70742616, 70742484),
    340: (70742532, 70742646, 70742568),
    341: (70742817, 70742943, 70742733),
    342: (70742808, 70742892, 70742658),
    343: (70742796, 70742904, 70742718),
    344: (70742787, 70742916, 70742721),
    345: (70742751, 70742901, 70742652),
    346: (70742838, 70742949, 70742757),
    347: (70742856, 70742955, 70742793),
    348: (70742844, 70742952, 70742766),
    349: (70742841, 70742958, 70742763),
    350: (70742826, 70742886, 70742673),
    351: (70742580, 70742562, 70742436),
    354: (70742550, 70742607, 70742421),
    355: (70742523, 70742610, 70742493),
    356: (70742487, 70742541, 70742442),
    357: (70742478, 70742571, 70742397),
    358: (70742499, 70742577, 70742412),
    359: (70742547, 70742559, 70742400),
    361: (70742508, 70742553, 70742427),
    362: (70742589, 70742625, 70742433),
    363: (70742544, 70742622, 70742457),
    364: (70742790, 70742931, 70742760),
    365: (70742520, 70742832, 70742667),
    368: (70742475, 70742514, 70742394),
}
SUBJECTS = list(FILE_IDS)
# Paper rate. Runs 306/2B, 310/1B, 312/1B, 317/3B and 338/3B are at 50 Hz.
SFREQ = 25.0
# SNIRF rates deviate from 25 Hz by floating-point error.
SFREQ_STEP = 0.1
# Brite recordings start with samples at 2**-16, the lowest exported intensity.
BRITE_FLOOR = 2**-16
SFREQ_RTOL = 1e-5
N_PAIRS = 21
NBACK_EVENTS = {"1-back": 1, "2-back": 2, "3-back": 3}
REST_EVENTS = {"n-back": 1, "rest": 2}
# N-back blocks last 40 s. Their onsets are at least 56.8 s apart.
NBACK_INTERVAL = [-2, 40]
# Rest blocks last 20 s. Rest and n-back onsets are at least 19.76 s apart.
REST_INTERVAL = [-2, 18]
ACQUISITION = FnirsAcquisitionMetadata(
    sampling_rate=SFREQ,
    channel_types={"fnirs_cw_amplitude": 2 * N_PAIRS},
    hardware="Artinis Brite",
    # Recorded in Kamloops, CA.
    line_freq=60.0,
    montage="custom",
    # SNIRF probe wavelengths. Subjects 363, 364, 365 and 368 are at 760 and
    # 850 nm.
    wavelengths_nm=[762.0, 842.0],
    n_sources=10,
    n_detectors=8,
    n_short_channels=1,
    # montage-toolkit positions, constructed from the SNIRF 2D grids and
    # Fig. 1 of the thesis, with S5, S9 and D2 at Fp2, Fp1 and P4. The SNIRF
    # probe holds a planar layout, not the digitized positions.
    sensor_positions="3d",
    # 13 SNIRF aux channels named aux1 to aux13.
    other_modalities=["unlabelled aux"],
)
# 28 younger and 28 older adults, by the figshare folders Group1_YA and
# Group2_OA. The thesis reports demographics only for its 49-participant sample
# (thesis §2.1), so age and gender are left out:
# - 24 younger adults: 18-25 yrs, M = 22.1, SD = 1.2, 10 female, 14 male
# - 25 older adults: 65-91 yrs, M = 74.9, SD = 7.0, 17 female, 8 male
PARTICIPANTS = ParticipantMetadata(
    n_subjects=len(SUBJECTS),
    # Right-handedness and no neurological or psychological disorders were
    # inclusion criteria (thesis §2.1).
    handedness={"right": len(SUBJECTS)},
)
DOCUMENTATION = DocumentationMetadata(
    doi=DOI,
    investigators=["Jaida Leone Lewis", "Mark Rakobowchuk", "Claudia Gonzalez"],
    institution="Thompson Rivers University",
    country="CA",
    repository="figshare",
    data_url=f"https://doi.org/{DOI}",
    license="CC BY 4.0",
    publication_year=2024,
)


class BaseLewis2024Fnirs(BaseFNIRSDataset):
    """Shared loader for the Lewis 2024 SNIRF recordings.

    Each subject has one run per n-back load, keyed by load, not by
    acquisition order. Every run alternates four 20 s rest blocks with four
    40 s n-back blocks.
    """

    def __init__(self, events, code, interval, subjects=None, sessions=None):
        super().__init__(
            subjects=SUBJECTS,
            sessions_per_subject=1,
            events=events,
            code=code,
            interval=interval,
            paradigm="fnirsNBack",
            doi=DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=True,
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        """Return the subject's 1-, 2- and 3-back SNIRF paths."""
        del update_path
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        return [
            dl.data_dl(
                f"{BASE_URL}/{file_id}", DOWNLOAD_CODE, path, force_update, verbose
            )
            for file_id in FILE_IDS[subject]
        ]

    def _get_single_subject_data(self, subject):
        sessions = {}
        for run, (load, source) in enumerate(zip(LOADS, self.data_path(subject))):
            raw = self._read_run(source)
            raw.annotations.rename(self._annotation_map(load))
            self._add_run(sessions, "0fnirs", self._standardize_raw(raw), str(run))
        return sessions

    @classmethod
    def _read_run(cls, source):
        with warnings.catch_warnings():
            # The montage below replaces the planar SNIRF probe positions.
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message="The data only contains 2D location information.*",
            )
            raw = mne.io.read_raw_snirf(source, preload=True, verbose=False)
        raw.set_montage(cls._load_montage_from_json(MONTAGE_PATH)[0])
        raw.reorder_channels(paired_fnirs_channel_order(raw.ch_names))
        raw = snap_raw_sfreq(raw, SFREQ_STEP, SFREQ_RTOL)
        raw = _crop_leading_clipped_samples(raw, floor=BRITE_FLOOR)
        # Each SNIRF file stores every stim group twice (stim1 and stim01).
        raw = deduplicate_annotations(raw)
        raw = _drop_unfollowed_rest(raw)
        return raw

    @staticmethod
    def _annotation_map(load: int) -> dict[str, str]:
        """Map source annotations ``Nback`` and ``Rest`` to event names."""
        raise NotImplementedError


class Lewis2024FnirsNBack(BaseLewis2024Fnirs):
    """Lewis 2024 1-back, 2-back and 3-back fNIRS dataset.

    Visuospatial n-back: a blue box appears for 0.5 s at one of six locations
    every 2 s, and participants press whether it is at the same location as n
    boxes ago. Each load is one run of four 40 s blocks [1]_.

    Notes
    -----
    Rest blocks are not loaded as a class. 1-back is always the first run.
    Half of the participants then perform 2-back, the other half 3-back.
    The figshare record holds 57 participants, 28 younger and 29 older adults.
    The thesis reports 49 after excluding 3 for poor signal quality.
    Participant 337 is excluded: its 2-back and 3-back files hold the same
    recording.

    References
    ----------
    .. [1] Lewis, J. L. (2024). Using fNIRS to identify age-related
           neurocognitive changes in working memory. B.Sc. Honours thesis,
           Thompson Rivers University.
    """

    METADATA = DatasetMetadata(
        acquisition=ACQUISITION,
        participants=PARTICIPANTS,
        experiment=ExperimentMetadata(
            paradigm="fnirsNBack",
            task_type="n-back working memory",
            events=NBACK_EVENTS,
            n_classes=len(NBACK_EVENTS),
            class_labels=list(NBACK_EVENTS),
            trial_duration=40.0,
            stimulus_type="box location",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DOCUMENTATION,
        data_structure=DataStructureMetadata(
            n_trials=12,
            n_trials_per_class={label: 4 for label in NBACK_EVENTS},
            trials_context="per subject",
        ),
        runs_per_session=len(LOADS),
        file_format="SNIRF",
        external_links={"thesis": THESIS_URL},
    )
    skip_evaluations: ClassVar = {
        WithinSessionEvaluation: "each load is a separate recording, so folds "
        "confound load with recording",
    }

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            NBACK_EVENTS, "Lewis2024FnirsNBack", NBACK_INTERVAL, subjects, sessions
        )

    @staticmethod
    def _annotation_map(load: int) -> dict[str, str]:
        return {"Nback": f"{load}-back"}


class Lewis2024FnirsNBackRest(BaseLewis2024Fnirs):
    """Lewis 2024 n-back versus rest fNIRS dataset.

    Visuospatial 1-, 2- and 3-back blocks of 40 s, each after 20 s of rest
    watching the word "rest" [1]_.

    Notes
    -----
    The n-back class pools all three loads.
    The figshare record holds 57 participants, 28 younger and 29 older adults.
    The thesis reports 49 after excluding 3 for poor signal quality.
    Participant 337 is excluded: its 2-back and 3-back files hold the same
    recording.

    References
    ----------
    .. [1] Lewis, J. L. (2024). Using fNIRS to identify age-related
           neurocognitive changes in working memory. B.Sc. Honours thesis,
           Thompson Rivers University.
    """

    METADATA = DatasetMetadata(
        acquisition=ACQUISITION,
        participants=PARTICIPANTS,
        experiment=ExperimentMetadata(
            paradigm="fnirsNBack",
            task_type="n-back working memory",
            events=REST_EVENTS,
            n_classes=len(REST_EVENTS),
            class_labels=list(REST_EVENTS),
            trial_duration=20.0,
            stimulus_type="box location or rest text",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DOCUMENTATION,
        data_structure=DataStructureMetadata(
            n_trials=24,
            n_trials_per_class={label: 12 for label in REST_EVENTS},
            trials_context="per subject",
        ),
        runs_per_session=len(LOADS),
        file_format="SNIRF",
        external_links={"thesis": THESIS_URL},
    )

    def __init__(self, subjects=None, sessions=None):
        super().__init__(
            REST_EVENTS, "Lewis2024FnirsNBackRest", REST_INTERVAL, subjects, sessions
        )

    @staticmethod
    def _annotation_map(load: int) -> dict[str, str]:
        del load
        return {"Nback": "n-back", "Rest": "rest"}


def _drop_unfollowed_rest(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Drop ``Rest`` annotations not directly followed by ``Nback``.

    Runs 318/2B, 358/3B and 365/1B-3B hold an extra ``Rest`` before the first
    block, 20 to 90 s before the next ``Rest``, so its rest period is unknown.
    """
    order = np.argsort(raw.annotations.onset)
    descriptions = raw.annotations.description[order]
    unfollowed = [
        index
        for index, description, following in zip(
            order, descriptions, [*descriptions[1:], None]
        )
        if description == "Rest" and following != "Nback"
    ]
    raw.annotations.delete(unfollowed)
    return raw
