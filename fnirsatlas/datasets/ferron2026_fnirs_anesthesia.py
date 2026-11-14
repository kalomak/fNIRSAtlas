"""Ferron2026 general anesthesia fNIRS dataset (OpenNeuro ds004541)."""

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

OPENNEURO_ID = "ds004541"
CODE = "Ferron2026FnirsAnesthesia"
# No paper exists. The data record README states "In preperation".
DOI = "10.18112/openneuro.ds004541.v1.0.0"
PARADIGM = "fnirsAnesthesia"
TASK = "anesthesia"
SUBJECTS = [2, 3, 4, 7, 8, 9, 10, 11]
# Subject 11 has a second recording 30 min after the first. Its SNIRF file has
# no markers and the data record has no events.tsv for it.
SESSIONS = {subject: ["01"] for subject in SUBJECTS} | {11: ["01", "02"]}
# Marker names of the SNIRF files. The data record does not describe them.
EVENTS = {
    "baseline": 1,
    "start": 2,
    "verbal/soft": 3,
    "verbal/strong": 4,
    "motor": 5,
    "tetanic/1": 6,
    "tetanic/2": 7,
    "loc": 8,
    "end": 9,
    "roc": 10,
    "other": 11,
}
SFREQ = 7.8125
WAVELENGTHS_NM = [760.0, 850.0]


class Ferron2026FnirsAnesthesia(BaseBIDSFNIRSDataset):
    """Ferron2026 fNIRS dataset of patients undergoing general anesthesia.

    One continuous recording per patient spanning induction of and recovery
    from general anesthesia, with markers for clinical events such as verbal,
    motor and tetanic stimulation and loss and recovery of consciousness [1]_.

    Notes
    -----
    Recording-only: each marker occurs about once per recording, in an order
    that varies between patients, and markers have no recorded duration.
    Three montages of 8 sources and 8 detectors: 19 source-detector pairs for
    subject 2, 20 for subjects 3-9 and 15 other pairs for subjects 10 and 11.
    Each recording keeps its own channels. Session ``02`` of subject 11 has no
    markers and is loaded without annotations. Both sessions of subject 11
    contain samples of zero intensity. The simultaneous EEG is not loaded.

    References
    ----------
    .. [1] Ferrón, C. S., González, G. V., & Araya, C. V. (2026). Multimodal
           EEG-fNIRS data from patients undergoing general anesthesia
           (version 1.0.0). OpenNeuro.
           https://doi.org/10.18112/openneuro.ds004541.v1.0.0
    """

    METADATA = DatasetMetadata(
        acquisition=FnirsAcquisitionMetadata(
            sampling_rate=SFREQ,
            # Subjects 3-9. Subject 2 has 38 channels, subjects 10 and 11 have 30.
            channel_types={"fnirs_cw_amplitude": 40},
            # Not named in the data record.
            hardware="unknown",
            montage="custom",
            wavelengths_nm=WAVELENGTHS_NM,
            n_sources=8,
            n_detectors=8,
            # Source-detector distances are 25-43 mm.
            n_short_channels=0,
            # SNIRF probe positions in the head frame, one set per montage.
            sensor_positions="3d",
            other_modalities=["EEG"],
        ),
        # participants.tsv has no values.
        participants=ParticipantMetadata(n_subjects=len(SUBJECTS)),
        experiment=ExperimentMetadata(
            paradigm=PARADIGM,
            task_type="general anesthesia",
            events=EVENTS,
            n_classes=len(EVENTS),
            class_labels=list(EVENTS),
            mode="offline",
        ),
        documentation=DocumentationMetadata(
            doi=DOI,
            investigators=[
                "Catalina Saini Ferrón",
                "Gabriela Vargas González",
                "Carlos Valle Araya",
            ],
            repository="OpenNeuro",
            data_url=f"https://doi.org/{DOI}",
            license="CC0",
            publication_year=2026,
        ),
        data_structure=DataStructureMetadata(trials_context="per subject"),
        file_format="BIDS SNIRF",
    )
    _bids_task = TASK
    _bids_subject_format = "{:02d}"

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

    def _load_raw(self, bids_path, subject):
        raw = super()._load_raw(bids_path, subject)
        # Markers are time points. The 5 s durations in the SNIRF files are
        # placeholders.
        raw.annotations.set_durations(0.0)
        return raw

    def _openneuro_file_paths(self, subject):
        files = ["dataset_description.json", "participants.json", "participants.tsv"]
        for session in SESSIONS[subject]:
            base = (
                f"sub-{subject:02d}/ses-{session}/nirs/sub-{subject:02d}_ses-{session}"
            )
            run = f"{base}_task-{TASK}"
            files += [
                f"{base}_coordsystem.json",
                f"{base}_optodes.tsv",
                f"{run}_channels.tsv",
                f"{run}_nirs.json",
                f"{run}_nirs.snirf",
            ]
        return files
