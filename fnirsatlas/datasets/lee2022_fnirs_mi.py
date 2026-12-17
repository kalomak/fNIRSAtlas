"""Lee2022 upper-limb motor imagery fNIRS dataset (OpenNeuro ds004022)."""

import io
from pathlib import Path

import mne
import numpy as np
from moabb.datasets.metadata.schema import (
    DatasetMetadata,
    DataStructureMetadata,
    DocumentationMetadata,
    ExperimentMetadata,
    ParticipantMetadata,
)
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader

from .base import BaseFNIRSDataset
from .metadata import FnirsAcquisitionMetadata
from .openneuro import download_openneuro_dataset_files

OPENNEURO_ID = "ds004022"
CODE = "Lee2022FnirsMI"
# No publication describes the dataset, so the data DOI is used.
DOI = "10.18112/openneuro.ds004022.v1.0.0"
PARADIGM = "fnirsMotorImagery"
MONTAGE_PATH = Path(__file__).parent / "montages" / "lee2022_montage_3d.json"
SUBJECTS = list(range(1, 8))
RUNS = (1, 2, 3)
EVENTS = {"reaching": 1, "grasping": 2, "lifting": 3, "twisting": 4}
# ``mrk.toe`` codes of the class cues, named in ``mrk.clab`` as Reash (sic),
# Grasp, Lift and Twist.
CUE_CODES = {3: "reaching", 4: "grasping", 5: "lifting", 6: "twisting"}
# ``mrk.clab`` "MI Start Onset", 7 s after the cue (4 s cue, 3 s ready).
IMAGERY_ONSET_CODE = 8
TRIALS_PER_RUN = 40
TRIAL_DURATION = 5
WAVELENGTHS = (760, 850)
SFREQ = 7.8125
N_PAIRS = 12
# Imagery onsets are at least 18.432 s apart in the source data. Four runs end
# 13.3-14.8 s after their last onset, so their last epoch is dropped.
INTERVAL = [-2, 15]


class Lee2022FnirsMI(BaseFNIRSDataset):
    """Lee2022 four-class right upper-limb motor imagery fNIRS dataset.

    Imagery of reaching, grasping, lifting or twisting with the right arm in
    patients with orthopedic impairment, with simultaneous EEG. Each trial is
    3 s fixation, 4 s visual cue, 3 s ready and 5 s imagery [1]_.

    Notes
    -----
    Not in the default benchmark: no decodable signal.
    No publication describes the dataset. Facts are from the OpenNeuro
    record and its files.
    The fNIRS signal is read as HbO and HbR in mmol/l from columns labelled
    760 and 850 nm, see the loader. No intensity or optical density is
    published.
    The montage is not confirmed by the authors. Positions are from
    ``electrodes.tsv``, which has no fiducials or axis convention. Left-right
    and anterior-posterior are inferred from the recorded BBCI 2D layout.
    Each imagery onset is labelled by the first class cue of its trial. In
    sub-02 run-1 one ready marker reads as a second cue.
    All subjects, runs and trials are retained. Four runs end before the last
    epoch does, so 4 of 840 epochs are dropped.

    References
    ----------
    .. [1] Lee, S., Jung, H. R., Wang, I.-N., Jung, M.-K., Kim, H., & Kim,
           D.-J. (2022). Multimodal EEG and fNIRS Biosignal Acquisition during
           Motor Imagery Tasks in Patients with Orthopedic Impairment.
           OpenNeuro. https://doi.org/10.18112/openneuro.ds004022.v1.0.0
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            channel_types={"hbo": N_PAIRS, "hbr": N_PAIRS},
            # task_motorimagery_nirs.json and BBCI cnt.wavelengths.
            hardware="NIRx NIRScout",
            line_freq=60.0,
            montage="custom",
            wavelengths_nm=[float(w) for w in WAVELENGTHS],
            n_sources=8,
            n_detectors=4,
            n_short_channels=0,
            # montage-toolkit positions from the recorded optode coordinates
            # (cm, arbitrary origin) centered on their least-squares sphere,
            # oriented from the recorded BBCI 2D layout.
            sensor_positions="3d",
            other_modalities=["EEG"],
        ),
        participants=ParticipantMetadata(
            n_subjects=len(SUBJECTS),
            health_status="patients",
            clinical_population="orthopedic impairment",
            # participants.tsv.
            gender={"male": 3, "female": 4},
            handedness={"right": 6, "left": 1},
            age_min=48.0,
            age_max=83.0,
        ),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="right upper-limb motor imagery",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            trial_duration=float(TRIAL_DURATION),
            stimulus_type="visual cue",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Seho Lee",
                "Hee Ra Jung",
                "In-Nea Wang",
                "Min-Kyung Jung",
                "Hakseung Kim",
                "Dong-Joo Kim",
            ],
            institution="Korea University",
            country="KR",
            repository="OpenNeuro",
            data_url=f"https://doi.org/{DOI}",
            license="CC0",
            publication_year=2022,
        ),
        data_structure=DataStructureMetadata(
            n_trials=len(RUNS) * TRIALS_PER_RUN,
            n_trials_per_class={label: 30 for label in EVENTS},
            trials_context="per subject",
        ),
        runs_per_session=len(RUNS),
        # BBCI toolbox cnt, mnt and mrk structs, the signal as a MATLAB table.
        file_format="MATLAB",
    )

    def __init__(
        self, subjects: list[int] | None = None, sessions: list[str] | None = None
    ) -> None:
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
        self,
        subject: int,
        path: str | Path | None = None,
        force_update: bool = False,
        update_path: bool | None = None,
        verbose: bool | str | None = None,
    ) -> list[str | Path]:
        """Return the subject's three ``_nirs.mat`` run paths."""
        del update_path, verbose
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number {subject}")
        files = [self._run_file(subject, run) for run in RUNS]
        root = download_openneuro_dataset_files(
            OPENNEURO_ID, CODE, path, files, force_update
        )
        return [root / file for file in files]

    @staticmethod
    def _run_file(subject: int, run: int) -> str:
        sub = f"sub-{subject:02d}"
        return f"{sub}/fnirs/{sub}_task-motorimagery_run-{run}_nirs.mat"

    def _get_single_subject_data(
        self, subject: int
    ) -> dict[str, dict[str, mne.io.BaseRaw]]:
        sessions: dict[str, dict[str, mne.io.BaseRaw]] = {}
        for run, path in zip(RUNS, self.data_path(subject), strict=True):
            raw = self._standardize_raw(self._read_run(path))
            self._add_run(sessions, "0fnirs", raw, run_key=str(run - 1))
        return sessions

    def _read_run(self, path: str | Path) -> mne.io.RawArray:
        source = loadmat(path, squeeze_me=True, struct_as_record=False)
        cnt = source["nirs_data"].cnt.cnt
        mrk = source["nirs_data"].mrk.mrk

        # The files are BBCI toolbox structs. ``cnt.x`` is a MATLAB table,
        # which scipy keeps as an opaque object, so read its columns from the
        # MATLAB class workspace.
        data = _table_columns(source["__function_workspace__"]).T
        if data.shape[0] != 2 * N_PAIRS or len(cnt.clab) != 2 * N_PAIRS:
            raise ValueError(f"Unexpected Lee2022 channel count {data.shape}: {path}")

        # Columns are labelled "S#_D# 760" and "S#_D# 850", but hold BBCI
        # proc_BeerLambert output: deoxy in the low and oxy in the high
        # wavelength column, in mmol/l. The evidence is that every column
        # starts at exactly 0 (referenced to the first sample), the paired
        # columns correlate weakly or negatively unlike two optical densities,
        # the cardiac peak is stronger in the 850 column, its std is 2-7 times
        # the 760 column, and as mmol/l the oxy std is a plausible 0.2-0.6 uM.
        # Reorder each pair as HbO, HbR and convert mmol/l to M.
        pairs = [name.split()[0] for name in cnt.clab[::2]]
        if list(cnt.clab) != [f"{p} {w}" for p in pairs for w in WAVELENGTHS]:
            raise ValueError(f"Unexpected Lee2022 channel labels: {path}")
        data = data.reshape(N_PAIRS, 2, -1)[:, ::-1].reshape(2 * N_PAIRS, -1) * 1e-3

        montage, channel_map = self._load_montage_from_json(MONTAGE_PATH)
        names = [f"{channel_map[p]} {kind}" for p in pairs for kind in ("hbo", "hbr")]
        raw = self._make_raw(
            data, names, ["hbo", "hbr"] * N_PAIRS, SFREQ, montage=montage
        )
        self._populate_fnirs_metadata(raw, default_wavelengths=WAVELENGTHS)
        samples, labels = _imagery_events(mrk.pos, mrk.toe)
        raw.add_channels([self._make_stim_raw(raw.n_times, SFREQ, samples, labels)])
        return raw


def _table_columns(workspace: np.ndarray) -> np.ndarray:
    """Read the fNIRS signal, stored as a MATLAB ``table``, as ``(n_times, n_cols)``.

    ``scipy.io.loadmat`` cannot read MATLAB class objects such as ``table``.
    For ``cnt.x`` it returns an empty placeholder. MATLAB saves the object's
    contents separately, in the hidden ``__function_workspace__`` variable,
    which ``loadmat`` returns as raw bytes. Those bytes are a MAT-file without
    its 128 byte header, so this function adds a header and parses them with
    scipy's MAT-file reader. The parsed table is a cell array::

        cell 2: {column_1, ..., column_n}   the signal, one array per column
        cell 4: n_times
        cell 6: n_cols

    Parameters
    ----------
    workspace : np.ndarray
        ``loadmat(...)["__function_workspace__"]`` of a file whose only
        MATLAB object is the table.
    """
    stream = workspace.tobytes()
    # The stream starts with the 2 byte version and 2 byte endian indicator of
    # the file header, then 4 padding bytes.
    header = b" " * 124 + stream[:4]
    reader = MatFile5Reader(
        io.BytesIO(header + stream[8:]), struct_as_record=False, squeeze_me=False
    )
    reader.mat_stream.seek(len(header))
    reader.initialize_read()
    var_header, _ = reader.read_var_header()
    cells = reader.read_var_array(var_header, process=False)[0, 0].MCOS[0][3].ravel()
    columns = np.column_stack([column.ravel() for column in cells[2].ravel()])
    if columns.shape != (int(cells[4].item()), int(cells[6].item())):
        raise ValueError(f"Unexpected MATLAB table shape {columns.shape}")
    return columns


def _imagery_events(
    positions: np.ndarray, codes: np.ndarray
) -> tuple[list[int], list[int]]:
    """Return imagery onset samples and their class labels.

    Each trial has a class cue followed by an imagery onset. The event is
    placed at the onset and labelled by the trial's cue. If a trial has two
    cues, the first is used.
    """
    samples: list[int] = []
    labels: list[int] = []
    cue: str | None = None
    for position, code in zip(positions, codes, strict=True):
        # sub-02 run-1 has a second cue code 3 in one trial, 6 s after its cue 6
        # and 3 s before imagery onset, where the ready marker 7 belongs. The
        # BBCI y matrix stores codes as bits (7 = 1110, 3 = 1100), so it is a
        # ready marker with one bit lost. Keep the first cue.
        if code in CUE_CODES and cue is None:
            cue = CUE_CODES[code]
        elif code == IMAGERY_ONSET_CODE:
            if cue is None:
                raise ValueError(f"Lee2022 imagery onset at {position} has no cue")
            # mrk.pos is a 1-based MATLAB sample index.
            samples.append(int(position) - 1)
            labels.append(EVENTS[cue])
            cue = None
    if len(samples) != TRIALS_PER_RUN:
        raise ValueError(
            f"Expected {TRIALS_PER_RUN} Lee2022 trials, got {len(samples)}"
        )
    return samples, labels
