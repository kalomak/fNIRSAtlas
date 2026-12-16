"""
=====================
Quality preprocessing
=====================

Enable quality checks, motion correction and bad-epoch dropping.

The default preprocessing is light: optical density, short-channel removal,
Beer-Lambert law, a 0.01-0.5 Hz band-pass filter and resampling.
``QUALITY_PREPROCESSING`` adds flat, SNR, scalp coupling index (SCI) and peak
spectral power (PSP) checks, temporal derivative distribution repair (TDDR) and
dropping of epochs with mostly bad channels.
"""

# Authors: Kalle Mäkelä
#
# License: MIT

import numpy as np
from moabb.evaluations import WithinSessionEvaluation

from fnirsatlas import FNIRSClassification, Luke2021FnirsTapping
from fnirsatlas.datasets.preprocessing import bad_data_mask
from fnirsatlas.paradigms.fnirs import QUALITY_PREPROCESSING
from fnirsatlas.pipelines.defaults import make_fnirs_lda_pipeline

# %%
# Light and quality paradigms
# ---------------------------
#
# ``preprocessing`` replaces the given options of
# ``fnirsatlas.paradigms.fnirs.PREPROCESSING``.

print(QUALITY_PREPROCESSING)
light = FNIRSClassification()
quality = FNIRSClassification(preprocessing=QUALITY_PREPROCESSING)

# %%
# Bad data per check
# ------------------
#
# The checks mark bad segments as channel-specific annotations. The epoching
# interpolates bad channels in the epochs they overlap. Flat and SNR checks
# need continuous-wave amplitude, SCI and PSP optical density, so they do not
# apply to datasets distributed as HbO/HbR.

dataset = Luke2021FnirsTapping()
raws, _, _ = quality.get_data(dataset, subjects=[1], return_raws=True)
checks = ["BAD_invalid", "BAD_flat", "BAD_snr", "BAD_sci", "BAD_psp"]
for check in checks:
    fraction = np.mean([bad_data_mask(raw, [check]).mean() for raw in raws])
    print(f"{check}: {100 * fraction:.1f}% of samples")

# %%
# Dropped epochs
# --------------
#
# Epochs where more than half of the channels are bad and fewer than 8
# source-detector pairs are good are dropped.

for name, paradigm in (("light", light), ("quality", quality)):
    epochs, _, _ = paradigm.get_data(dataset, subjects=[1], return_epochs=True)
    print(f"{name}: {len(epochs)} epochs")

# %%
# Light and quality preprocessing in one evaluation
# -------------------------------------------------
#
# The suffix keeps the cached results of the two paradigms apart.

pipelines = {"Windowed + LDA": make_fnirs_lda_pipeline()}
dataset = Luke2021FnirsTapping(subjects=[1, 2, 3, 4, 5])
for name, paradigm in (("light", light), ("quality", quality)):
    evaluation = WithinSessionEvaluation(
        paradigm=paradigm, datasets=[dataset], suffix=f"quality_tutorial_{name}"
    )
    scores = evaluation.process(pipelines)
    print(f"{name}: accuracy {scores['score'].mean():.3f}")
