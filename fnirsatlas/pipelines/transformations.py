"""Transformations for fNIRS pipeline data."""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class WindowedFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract per-window features from chromophore epoch arrays.

    Splits each epoch into ``n_windows`` temporal segments and computes
    summary statistics per channel per window. The result is a 2D array
    suitable for classifiers such as LDA.

    Parameters
    ----------
    n_windows : int
        Number of equal-length temporal windows (default 6).
    features : list of str
        Features to compute per window. Supported values are ``"mean"``,
        ``"std"``, and ``"slope"``.

    Notes
    -----
    Input must have shape ``(trials, channels, timepoints)``. Features are
    computed per channel.
    """

    def __init__(self, n_windows=6, features=None):
        self.n_windows = n_windows
        self.features = features if features is not None else ["mean"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if X.ndim != 3:
            raise ValueError(f"X must be 3-dimensional, got {X.ndim}")
        n_samples, n_ch, n_time = X.shape
        windows = np.array_split(np.arange(n_time), self.n_windows)
        feats = []
        n_empty = sum(len(idx) == 0 for idx in windows)
        if n_empty:
            warnings.warn(
                f"WindowedFeatureExtractor produced {n_empty} empty window(s), "
                f"likely because n_windows={self.n_windows} exceeds the available "
                f"timepoints={n_time}. Zero-valued features will be used for those "
                "windows.",
                RuntimeWarning,
                stacklevel=2,
            )
        for idx in windows:
            seg = X[:, :, idx]
            if seg.shape[-1] == 0:
                feats.extend(
                    np.zeros((n_samples, n_ch), dtype=X.dtype) for _ in self.features
                )
                continue
            if "mean" in self.features:
                feats.append(seg.mean(-1))
            if "std" in self.features:
                feats.append(seg.std(-1))
            if "slope" in self.features:
                feats.append(self._slope(seg))
        return np.concatenate(feats, axis=1)

    @staticmethod
    def _slope(seg):
        if seg.shape[-1] <= 1:
            return np.zeros(seg.shape[:2], dtype=seg.dtype)
        t = np.arange(seg.shape[-1], dtype=seg.dtype)
        t -= t.mean()
        denom = (t**2).sum()
        return np.einsum("ijk,k->ij", seg, t) / denom

    def get_feature_names(self, n_ch):
        """Return names matching the columns produced by ``transform``."""
        return [
            f"win{window + 1}_{feature}_ch{channel + 1}"
            for window in range(self.n_windows)
            for feature in self.features
            for channel in range(n_ch)
        ]


class StandardScalerND(TransformerMixin, BaseEstimator):
    """Standardize an N-dimensional array along selected axes.

    Parameters
    ----------
    dim : int, tuple of int, or None
        Axes used to calculate the mean and standard deviation. The default
        uses the trial axis ``0``.

    Notes
    -----
    For input shaped ``(trials, chromophores, channels, timepoints)``, use
    ``dim=(0, 2, 3)`` to scale each chromophore independently.
    """

    def __init__(self, dim=None):
        self.dim = dim

    def fit(self, X, y=None):
        """Compute means and standard deviations."""
        axis = self.dim if self.dim is not None else 0
        self.means_ = np.mean(X, axis=axis, keepdims=True)
        self.stds_ = np.std(X, axis=axis, keepdims=True)
        return self

    def transform(self, X):
        """Standardize ``X`` using the fitted statistics."""
        if not hasattr(self, "means_"):
            raise RuntimeError("The scaler has not been fitted yet.")
        return (X - self.means_) / (self.stds_ + 1e-8)


class TimeCropper(TransformerMixin, BaseEstimator):
    """Keep the samples inside a time interval.

    Parameters
    ----------
    interval : tuple of float
        Inclusive ``(start, end)`` in seconds from the first sample. With the
        default paradigm ``tmin=0``, the first sample is the event onset.
    sfreq : float
        Sampling frequency in Hz (default 5.0, the paradigm default).

    Notes
    -----
    Crops the last axis, so any input ending in timepoints works, e.g.
    ``(trials, chromophores, channels, timepoints)``.
    """

    def __init__(self, interval, sfreq=5.0):
        self.interval = interval
        self.sfreq = sfreq

    def fit(self, X, y=None):
        """Return the stateless fitted transformer."""
        return self

    def transform(self, X):
        """Return ``X`` cropped to the interval."""
        start, end = (round(t * self.sfreq) for t in self.interval)
        n_time = X.shape[-1]
        if not 0 <= start <= end < n_time:
            raise ValueError(
                f"interval {self.interval} at sfreq={self.sfreq} does not fit "
                f"in {n_time} timepoints"
            )
        return X[..., start : end + 1]


class ChannelSplitter(TransformerMixin, BaseEstimator):
    """Split interleaved chromophores into their own dimension.

    Assumes channels are interleaved by chromophore, as MNE and this package
    orders them: ``S1_D1 hbo, S1_D1 hbr, S1_D2 hbo, S1_D2 hbr, ...``.

    Parameters
    ----------
    n_chromophores : int
        Number of chromophores per channel.
    """

    def __init__(self, n_chromophores=2):
        self.n_chromophores = n_chromophores

    def fit(self, X, y=None):
        """Return the stateless fitted transformer."""
        return self

    def transform(self, X):
        """Move the chromophore of each channel into its own dimension.

        Parameters
        ----------
        X : ndarray, shape (trials, channels * chromophores, timepoints)
            Channels interleaved by chromophore.

        Returns
        -------
        ndarray, shape (trials, chromophores, channels, timepoints)
        """
        if X.ndim != 3:
            raise ValueError(f"X must be 3-dimensional, got {X.ndim}")
        trials, n_channels, times = X.shape
        if n_channels % self.n_chromophores:
            raise ValueError(
                f"{n_channels} channels do not split into "
                f"{self.n_chromophores} chromophores"
            )
        X = X.reshape(trials, -1, self.n_chromophores, times)
        return X.transpose(0, 2, 1, 3)


class ChannelMerger(TransformerMixin, BaseEstimator):
    """Merge a chromophore dimension back into interleaved channels.

    The inverse of :class:`ChannelSplitter`.
    """

    def fit(self, X, y=None):
        """Return the stateless fitted transformer."""
        return self

    def transform(self, X):
        """Interleave the chromophores of each channel.

        Parameters
        ----------
        X : ndarray, shape (trials, chromophores, channels, timepoints)

        Returns
        -------
        ndarray, shape (trials, channels * chromophores, timepoints)
            Channels ordered ``S1_D1 hbo, S1_D1 hbr, S1_D2 hbo, ...``.
        """
        if X.ndim != 4:
            raise ValueError(f"X must be 4-dimensional, got {X.ndim}")
        trials, _, _, times = X.shape
        return X.transpose(0, 2, 1, 3).reshape(trials, -1, times)


class UnsqueezeLayer(TransformerMixin, BaseEstimator):
    """Insert a singleton dimension into an array.

    Parameters
    ----------
    dim : int
        Position of the new dimension. With the default ``dim=1``, input
        shaped ``(trials, channels, timepoints)`` becomes ``(trials, 1,
        channels, timepoints)``.
    """

    def __init__(self, dim=1):
        self.dim = dim

    def fit(self, X, y=None):
        """Return the stateless fitted transformer."""
        return self

    def transform(self, X):
        """Insert the configured dimension."""
        return np.expand_dims(X, axis=self.dim)
