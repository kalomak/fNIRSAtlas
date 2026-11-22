"""Tests for evaluations that respect a dataset's skipped evaluations."""

import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from synthetic import MockDataset

from fnirsatlas import (
    CrossSubjectEvaluation,
    FNIRSClassification,
    Lewis2024FnirsNBack,
    NBack,
    WithinSessionEvaluation,
    benchmark,
)
from fnirsatlas.pipelines import StandardScalerND, WindowedFeatureExtractor


def test_within_session_rejects_dataset_that_skips_it(tmp_path):
    with pytest.raises(Exception, match="folds confound load with recording"):
        WithinSessionEvaluation(
            paradigm=NBack(), datasets=[Lewis2024FnirsNBack()], hdf5_path=tmp_path
        )


def test_cross_subject_accepts_dataset_that_skips_within_session(tmp_path):
    evaluation = CrossSubjectEvaluation(
        paradigm=NBack(), datasets=[Lewis2024FnirsNBack()], hdf5_path=tmp_path
    )
    assert [dataset.code for dataset in evaluation.datasets] == ["Lewis2024FnirsNBack"]


def test_benchmark_leaves_out_skipped_evaluation(tmp_path):
    with pytest.raises(ValueError, match="No compatible datasets selected"):
        benchmark.fnirs_benchmark(
            paradigms=["FNIRSClassification"],
            evaluations=["WithinSession"],
            include_datasets=["Lewis2024FnirsNBack"],
            results=tmp_path / "results",
            output=tmp_path / "output",
        )


class ShortSubjectDataset(MockDataset):
    """MockDataset whose subject 3 has only 4 epochs, 2 per class."""

    def _get_single_subject_data(self, subject):
        self.N_EPOCHS = 4 if subject == 3 else MockDataset.N_EPOCHS
        return super()._get_single_subject_data(subject)


def test_within_session_skips_session_with_too_few_trials_per_class(tmp_path, caplog):
    evaluation = WithinSessionEvaluation(
        paradigm=FNIRSClassification(),
        datasets=[ShortSubjectDataset()],
        hdf5_path=tmp_path,
    )
    scores = evaluation.process(
        {
            "logreg": make_pipeline(
                WindowedFeatureExtractor(n_windows=5, features=["mean"]),
                StandardScalerND(),
                LogisticRegression(),
            )
        }
    )
    assert sorted(scores.subject.astype(int)) == [1, 2]
    assert "fewer trials than folds" in caplog.text
