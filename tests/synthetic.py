"""Synthetic fNIRS modules for tests."""

from typing import ClassVar

import mne
import numpy as np

from fnirsatlas.datasets.base import BaseFNIRSDataset


class MockDataset(BaseFNIRSDataset):
    """Three subjects with 40 alternating left/right epochs each.

    Left activates S1_D1 and right S2_D2, except in subject 3 where the
    mapping is swapped, so subjects differ.
    """

    PAIRS: ClassVar = ["S1_D1", "S2_D2"]
    N_EPOCHS = 40
    SFREQ = 10.0

    def __init__(self):
        super().__init__(
            subjects=[1, 2, 3],
            sessions_per_subject=1,
            events={"left": 1, "right": 2},
            code="MockDataset",
            interval=[0, 10],
            paradigm="fnirsMotorExecution",
            return_all_modalities=True,
        )

    def _get_single_subject_data(self, subject):
        rng = np.random.default_rng(subject)
        onsets = 10.0 + 20.0 * np.arange(self.N_EPOCHS)
        labels = ["left", "right"] * (self.N_EPOCHS // 2)
        times = np.arange(int((onsets[-1] + 30) * self.SFREQ)) / self.SFREQ
        data = rng.normal(scale=0.5e-6, size=(2 * len(self.PAIRS), len(times)))
        for onset, label in zip(onsets, labels):
            pair = (label == "left") == (subject != 3)
            active = (times >= onset) & (times < onset + 10)
            data[0 if pair else 2, active] += 1e-6
        ch_names = [f"{pair} {kind}" for pair in self.PAIRS for kind in ("hbo", "hbr")]
        raw = self._make_raw(
            data=data,
            ch_names=ch_names,
            ch_types=[name.split()[1] for name in ch_names],
            sfreq=self.SFREQ,
        )
        for channel in raw.info["chs"]:
            # midpoint, then 3 cm apart source and detector positions
            offset = 0.05 * self.PAIRS.index(channel["ch_name"].split()[0])
            channel["loc"][:3] = (offset, 0.0, 0.0)
            channel["loc"][3:6] = (offset - 0.015, 0.0, 0.0)
            channel["loc"][6:9] = (offset + 0.015, 0.0, 0.0)
        raw.set_annotations(
            mne.Annotations(onset=onsets, duration=10.0, description=labels)
        )
        return self._single_run_session(self._standardize_raw(raw))

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        return []


class PreprocessingDataset(BaseFNIRSDataset):
    """Two subjects of the same recording, acquired at different sampling rates.

    S1_D1 and S2_D2 are 3 cm long. S1_D1 hbo has a bad segment overlapping
    only the first epoch, and a non-channel bad segment overlaps only the
    second epoch. S3_D3 is a 1 cm short channel. With the default interval,
    the first epoch starts 0.07 s after the recording start.
    """

    SFREQS: ClassVar = {1: 25.0, 2: 12.5}
    ONSETS: ClassVar = [2.05, 60.0, 100.0]
    PAIRS: ClassVar = {"S1_D1": 0.03, "S2_D2": 0.03, "S3_D3": 0.01}

    def __init__(self, interval=(-1.98, 15)):
        # The default start is off the sample grid at every rate used here.
        super().__init__(
            subjects=[1, 2],
            sessions_per_subject=1,
            events={"left": 1, "right": 2},
            code="PreprocessingDataset",
            interval=list(interval),
            paradigm="fnirsMotorExecution",
            return_all_modalities=True,
        )

    def _get_single_subject_data(self, subject):
        sfreq = self.SFREQS[subject]
        times = np.arange(int(150 * sfreq)) / sfreq
        wave = np.sin(0.05 * 2 * np.pi * times) * 1e-6
        ch_names = [f"{pair} {kind}" for pair in self.PAIRS for kind in ("hbo", "hbr")]
        raw = self._make_raw(
            data=np.vstack([wave * (scale + 1) for scale in range(len(ch_names))]),
            ch_names=ch_names,
            ch_types=[name.split()[1] for name in ch_names],
            sfreq=sfreq,
        )
        for channel in raw.info["chs"]:
            # midpoint, then the source and detector positions fNIRS needs
            pair = channel["ch_name"].split()[0]
            offset = 0.03 * list(self.PAIRS).index(pair) + 0.03
            half_distance = self.PAIRS[pair] / 2
            channel["loc"][:3] = (offset, 0.0, 0.0)
            channel["loc"][3:6] = (offset - half_distance, 0.0, 0.0)
            channel["loc"][6:9] = (offset + half_distance, 0.0, 0.0)
        raw.set_annotations(
            mne.Annotations(
                onset=self.ONSETS,
                duration=[6.0, 6.0, 6.0],
                description=["left", "right", "left"],
            )
        )
        raw.annotations.append(raw.first_time, 10.0, "BAD_test", [["S1_D1 hbo"]])
        raw.annotations.append(raw.first_time + 70.0, 1.0, "BAD_block")
        return self._single_run_session(self._standardize_raw(raw))

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        return []
