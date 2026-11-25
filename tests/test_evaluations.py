"""Tests for evaluations."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from synthetic import MockDataset

from fnirsatlas import FNIRSClassification, WithinSessionEvaluation
from fnirsatlas.pipelines import StandardScalerND, WindowedFeatureExtractor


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
