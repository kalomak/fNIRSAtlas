import numpy as np

from fnirsatlas.splitters import SkipSmallStratifiedKFold


def test_skip_small_stratified_kfold_skips_session_with_small_class(caplog):
    splitter = SkipSmallStratifiedKFold(n_splits=5)
    large = np.repeat([0, 1], 5)
    small = np.array([0] * 5 + [1] * 4)

    assert len(list(splitter.split(large, large))) == 5
    assert list(splitter.split(small, small)) == []
    assert "fewer trials than folds" in caplog.text
