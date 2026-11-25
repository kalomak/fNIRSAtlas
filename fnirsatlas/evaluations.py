"""MOABB evaluations that respect a dataset's ``skip_evaluations``."""

import logging

from moabb.datasets.base import BaseDataset
from moabb.evaluations import base as moabb_base
from moabb.evaluations import evaluations as moabb_evaluations

from fnirsatlas.splitters import SkipSmallStratifiedKFold

log = logging.getLogger(__name__)


def skip_reason(
    dataset: BaseDataset, evaluation: type[moabb_base.BaseEvaluation]
) -> str | None:
    """Reason ``dataset`` skips ``evaluation``, or ``None``.

    Datasets list skipped evaluations as ``{evaluation class: reason}`` in
    ``skip_evaluations``.
    """
    return getattr(dataset, "skip_evaluations", {}).get(evaluation)


def evaluable_datasets(
    datasets: list[BaseDataset], evaluation: type[moabb_base.BaseEvaluation]
) -> list[BaseDataset]:
    """Datasets that do not skip ``evaluation``. Skipped ones are logged."""
    kept = []
    for dataset in datasets:
        reason = skip_reason(dataset, evaluation)
        if reason is None:
            kept.append(dataset)
        else:
            log.info("%s skips %s: %s", dataset.code, evaluation.__name__, reason)
    return kept


class SkipEvaluationsMixin(moabb_base.BaseEvaluation):
    """Rejects datasets that list the evaluation in ``skip_evaluations``."""

    def is_valid(self, dataset: BaseDataset) -> bool:
        return skip_reason(dataset, type(self)) is None and super().is_valid(dataset)

    def _get_incompatibility_reason(self, dataset: BaseDataset) -> str:
        return skip_reason(dataset, type(self)) or super()._get_incompatibility_reason(
            dataset
        )


class WithinSessionEvaluation(
    SkipEvaluationsMixin, moabb_evaluations.WithinSessionEvaluation
):
    """MOABB ``WithinSessionEvaluation`` respecting ``skip_evaluations``.

    ``cv_class`` defaults to ``SkipSmallStratifiedKFold``, so a session with
    fewer trials in a class than folds is skipped instead of failing.
    """

    def __init__(self, *args, cv_class=SkipSmallStratifiedKFold, **kwargs):
        super().__init__(*args, cv_class=cv_class, **kwargs)


class CrossSessionEvaluation(
    SkipEvaluationsMixin, moabb_evaluations.CrossSessionEvaluation
):
    """MOABB ``CrossSessionEvaluation`` respecting ``skip_evaluations``."""


class CrossSubjectEvaluation(
    SkipEvaluationsMixin, moabb_evaluations.CrossSubjectEvaluation
):
    """MOABB ``CrossSubjectEvaluation`` respecting ``skip_evaluations``."""
