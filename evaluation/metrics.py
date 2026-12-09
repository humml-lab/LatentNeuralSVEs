"""Metrics for comparing generated (SDE / SVE) paths against ground-truth process samples.

Paths are torch tensors of shape (T, batch, dim), matching `process.sample_batch`
and the decoded outputs in `utils.py`.
"""

import numpy as np
import torch
from scipy.stats import wasserstein_distance


def _flat(paths: torch.Tensor) -> np.ndarray:
    """(T, batch, dim) -> (T, batch * dim) numpy array."""
    return paths.detach().cpu().numpy().reshape(paths.shape[0], -1)


def _sanitize(x: np.ndarray) -> np.ndarray:
    """Clip to finite values, so a handful of exploded Euler rollouts cannot dominate the metric."""
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)


def autocorrelation(paths: torch.Tensor, max_lag: int = 20) -> np.ndarray:
    """Sample autocorrelation function, pooled over batch and dimension, lags 0..max_lag.

    Each path is demeaned over time. The lag products of all paths are summed and
    divided by the total sum of squares, the same for every lag (the biased
    estimator; it guarantees a positive-semidefinite ACF sequence).
    """
    x = _flat(paths)
    x = x - x.mean(axis=0, keepdims=True)
    T = x.shape[0]
    max_lag = min(max_lag, T - 1)
    full_denom = (x**2).sum() + 1e-8
    acf = []
    for lag in range(max_lag + 1):
        numer = (x[: T - lag] * x[lag:]).sum()
        acf.append(numer / full_denom)
    return np.array(acf)


def acf_error(
    real_paths: torch.Tensor,
    generated_paths: torch.Tensor,
    max_lag: int = 20,
) -> float:
    """Mean absolute error between real and generated ACFs — captures memory/roughness mismatch."""
    real_acf = autocorrelation(real_paths, max_lag)
    generated_acf = autocorrelation(generated_paths, max_lag)
    return float(np.abs(real_acf - generated_acf).mean())


def hurst_estimate(paths: torch.Tensor, min_lag: int = 1, max_lag: int = 20) -> dict:
    """Estimate the Hurst exponent via the structure-function scaling
    E[|X_{t+lag} - X_t|^2] ~ lag^{2H}, fit by OLS in log-log space.

    Works for both real and generated paths (independent of any model internals),
    so it directly compares the *roughness* of sampled trajectories rather than a
    fixed-lag summary like the ACF — catches local path texture the ACF error can miss.
    """
    x = _flat(paths)
    T = x.shape[0]
    max_lag = min(max_lag, T - 1)
    lags = np.arange(min_lag, max_lag + 1)
    msd = np.array([((x[lag:] - x[:-lag]) ** 2).mean() for lag in lags])
    log_lag = np.log(lags)
    log_msd = np.log(msd + 1e-12)
    slope, _ = np.polyfit(log_lag, log_msd, 1)
    return {
        "hurst": float(slope / 2.0),
        "lags": lags,
        "log_lag": log_lag,
        "log_msd": log_msd,
    }


def hurst_error(
    real_paths: torch.Tensor, generated_paths: torch.Tensor, **kwargs
) -> float:
    """Absolute difference between the real and generated paths' estimated Hurst exponent."""
    real_hurst = hurst_estimate(real_paths, **kwargs)["hurst"]
    generated_hurst = hurst_estimate(generated_paths, **kwargs)["hurst"]
    return float(abs(real_hurst - generated_hurst))


def kernel_error(true_kernel: np.ndarray, learned_kernel: np.ndarray) -> dict:
    """L2 and relative-L2 error between a true Volterra kernel and the SVE's learned
    kernel, evaluated on the same lag grid (`kernel_l2` is the root mean square
    over the grid, `kernel_rel_l2` the ratio of Euclidean norms). Complements the
    qualitative kernel plot with a single number per run.

    Also reports `kernel_shape_error`: the relative L2 error after optimally
    rescaling `learned_kernel` onto `true_kernel`'s scale,
    min_{lambda} ||lambda * learned_kernel - true_kernel||_2 / ||true_kernel||_2,
    with closed form lambda* = <learned_kernel, true_kernel> / ||learned_kernel||^2.
    `lambda*` is not constrained to be positive; for the positive kernels used
    here it is positive anyway.
    This is the metric to use with `scale="raw"` kernels: the model only pins
    down the kernel's *shape*, not its overall scale (Appendix A.4), so
    `kernel_l2`/`kernel_rel_l2` conflate that unidentified scale with actual
    shape-recovery error and can grow with capacity for that reason alone.
    `kernel_shape_error` factors the scale out.
    """
    true_kernel = np.asarray(true_kernel)
    learned_kernel = np.asarray(learned_kernel)
    diff = true_kernel - learned_kernel
    l2 = float(np.sqrt(np.mean(diff**2)))
    true_norm = np.linalg.norm(true_kernel)
    rel_l2 = float(np.linalg.norm(diff) / (true_norm + 1e-8))

    learned_sq_norm = np.dot(learned_kernel, learned_kernel)
    lambda_star = float(np.dot(learned_kernel, true_kernel) / (learned_sq_norm + 1e-8))
    shape_diff = lambda_star * learned_kernel - true_kernel
    shape_error = float(np.linalg.norm(shape_diff) / (true_norm + 1e-8))

    return {
        "kernel_l2": l2,
        "kernel_rel_l2": rel_l2,
        "kernel_shape_error": shape_error,
    }


def wasserstein_over_time(
    real_paths: torch.Tensor, generated_paths: torch.Tensor
) -> np.ndarray:
    """1-D Wasserstein distance between real and generated cross-sectional marginals, per time step."""
    real = _sanitize(real_paths.detach().cpu().numpy())
    generated = _sanitize(generated_paths.detach().cpu().numpy())
    return np.array(
        [
            wasserstein_distance(real[t].reshape(-1), generated[t].reshape(-1))
            for t in range(real.shape[0])
        ]
    )
