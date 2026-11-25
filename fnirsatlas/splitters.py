"""Splitters for MOABB evaluations."""

import logging

import numpy as np
from sklearn.model_selection import StratifiedKFold

log = logging.getLogger(__name__)


class SkipSmallStratifiedKFold(StratifiedKFold):
    """``StratifiedKFold`` that yields no folds when a class is smaller than ``n_splits``.

    For ``WithinSessionEvaluation(cv_class=...)``, which splits each session
    separately. A session with fewer trials in a class than folds is skipped
    with a warning instead of failing the whole evaluation.
    """

    def split(self, X, y, groups=None):
        labels, counts = np.unique(y, return_counts=True)
        if counts.min() < self.n_splits:
            log.warning(
                "Skipping session with fewer trials than folds (%d) in a class: %s",
                self.n_splits,
                dict(zip(labels.tolist(), counts.tolist())),
            )
            return
        yield from super().split(X, y, groups)
