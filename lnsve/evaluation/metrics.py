"""Metrics on paths of shape (time, sample, coordinate), as NumPy float64 arrays.

ACF (paper Eq. ACF): ensemble covariances Cov(X_s_m, X_s_{m+l}), averaged over the
M - l time pairs and pooled over coordinates, divided by the variance averaged
over all M times. Hurst: half the least-squares slope of the log mean squared
increments against the log physical lag. W1: one-dimensional marginal distances,
averaged over time and coordinates.
"""

import numpy as np
from scipy.stats import wasserstein_distance


def path_array(paths):
    """Paths (tensor or array) as a finite float64 array of shape (time, sample, coordinate)."""
    if hasattr(paths, "detach"):
        paths = paths.detach().cpu().numpy()
    values = np.asarray(paths, dtype=float)
    if values.ndim != 3 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("paths must be finite with shape (time, sample, coordinate)")
    return values


def lag_array(lags, number_of_times, minimum_lag):
    """Lags (in grid steps) as an integer array, checked against the path length."""
    lags = np.asarray(lags, dtype=int)
    if lags.ndim != 1 or np.any(lags < minimum_lag) or np.any(lags >= number_of_times):
        raise ValueError(
            f"lags must lie between {minimum_lag} and {number_of_times - 1}"
        )
    return lags


def autocorrelation(paths, lags):
    """ACF at the given lags (in grid steps); lag 0 gives 1."""
    values = path_array(paths)
    lags = lag_array(lags, len(values), minimum_lag=0)
    centered = values - values.mean(axis=1, keepdims=True)
    variance = np.mean(centered**2)
    if variance <= 0:
        raise ValueError("the ACF is undefined for constant paths")
    return np.array(
        [
            np.mean(centered[: len(centered) - lag] * centered[lag:]) / variance
            for lag in lags
        ]
    )


def structure_function(paths, lags):
    """Mean squared increment E|X_{t+l} - X_t|^2 at the given lags (in grid steps).

    Averaged over all start times t, samples and coordinates.
    """
    values = path_array(paths)
    lags = lag_array(lags, len(values), minimum_lag=1)
    return np.array([np.mean((values[lag:] - values[:-lag]) ** 2) for lag in lags])


def hurst_estimate(structure, physical_lags):
    """H = half the least-squares slope of log S(l) against log l."""
    structure, physical_lags = np.asarray(structure), np.asarray(physical_lags)
    if len(physical_lags) < 2 or np.any(structure <= 0) or np.any(physical_lags <= 0):
        raise ValueError(
            "the Hurst fit needs at least two positive lags and structure values"
        )
    return float(np.polyfit(np.log(physical_lags), np.log(structure), 1)[0] / 2)


def wasserstein_over_time(samples, reference):
    """W1 distance between the marginals of samples and reference at every time.

    Averaged over coordinates; returns one value per time. Sample counts may differ.
    """
    sample_values, reference_values = path_array(samples), path_array(reference)
    if (sample_values.shape[0], sample_values.shape[2]) != (
        reference_values.shape[0],
        reference_values.shape[2],
    ):
        raise ValueError(
            "samples and reference must have the same times and coordinates"
        )
    # scipy's W1 ends in a dot product. NumPy on macOS computes it with Apple's
    # Accelerate, which sets false floating-point flags for long inputs; NumPy then
    # warns (divide by zero, overflow, invalid). The values are correct.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        distances = np.array(
            [
                np.mean(
                    [
                        wasserstein_distance(
                            sample_values[t, :, d], reference_values[t, :, d]
                        )
                        for d in range(sample_values.shape[2])
                    ]
                )
                for t in range(len(sample_values))
            ]
        )
    if not np.isfinite(distances).all():  # what the warnings would have caught
        raise FloatingPointError("non-finite Wasserstein distance")
    return distances
