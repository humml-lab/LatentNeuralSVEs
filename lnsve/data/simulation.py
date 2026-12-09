"""Simulated data shared by training and evaluation: random streams, observation grid,
reference processes, cached reference paths and observation noise.

Reference processes X_t = X_0 + int_0^t K(t - s) dY_s, dY = b(X) dt + sigma(X) dW.
Each process provides kernel(lags), kernel_exponent (exponent alpha of a power
kernel, or None), coefficients(state) -> (drift, diffusion), dimension and
initial_value.
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path

import torch

from .fractional_ornstein_uhlenbeck import FractionalOrnsteinUhlenbeck
from .multi_timescale_ornstein_uhlenbeck import MultiTimescaleOrnsteinUhlenbeck
from .rough_heston import RoughHeston
from .volterra import hybrid_sample

# Keys are the `name` entries of the process configs.
PROCESSES = {
    "fractional_ornstein_uhlenbeck": FractionalOrnsteinUhlenbeck,
    "multi_timescale_ornstein_uhlenbeck": MultiTimescaleOrnsteinUhlenbeck,
    "rough_heston": RoughHeston,
}


def build_process(process_config):
    """process_config: dict such as {"name": "rough_heston", "hurst_index": 0.1, ...}."""
    keyword_arguments = dict(process_config)
    return PROCESSES[keyword_arguments.pop("name")](**keyword_arguments)


def make_generator(seed, device="cpu"):
    return torch.Generator(device=device).manual_seed(seed)


def observation_times(horizon, number_of_observations, horizon_multiplier=1.0):
    """Regular grid 0, D, 2D, ... with D = horizon / (number_of_observations - 1).

    horizon_multiplier = 2 extends it to [0, 2T] (extrapolation window).
    """
    number_of_intervals = number_of_observations - 1
    extended_number_of_intervals = round(number_of_intervals * horizon_multiplier)
    if (
        number_of_intervals < 1
        or abs(extended_number_of_intervals - number_of_intervals * horizon_multiplier)
        > 1e-8
    ):
        raise ValueError(
            "horizon must contain an integer number of observation intervals"
        )
    # arange * spacing, not linspace: the two round differently.
    return torch.arange(extended_number_of_intervals + 1, dtype=torch.float64) * (
        horizon / number_of_intervals
    )


CACHE_VERSION = (
    4  # part of every cache key; bump when the sampler changes (3: an earlier sampler)
)
NOISE_SEED_OFFSET = 1_000_000  # observation noise has its own random stream


def cache_key(process_config, times, batch_size, seed, substeps):
    """Fingerprint of a dataset: same settings, same file in the cache.

    The dictionary keys are part of the fingerprint: renaming one changes every
    cache file name.
    """
    specification = {
        "process": process_config,
        "times": times.tolist(),
        "batch_size": batch_size,
        "seed": seed,
        "substeps": substeps,
        "version": CACHE_VERSION,
    }
    return hashlib.sha256(
        json.dumps(specification, sort_keys=True).encode()
    ).hexdigest()


def reference_paths(
    process_config, times, batch_size, seed, *, substeps=4, directory="cache"
):
    """Clean paths (time, batch, dimension) from the cache, simulated once if missing.

    A file lock lets only one parallel worker simulate a missing dataset; the
    file is written under a temporary name and renamed, so it is never partial.
    """
    cache_file = Path(directory) / (
        cache_key(process_config, times, batch_size, seed, substeps) + ".pt"
    )
    if cache_file.exists():
        return torch.load(cache_file, weights_only=True)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.with_suffix(".lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if cache_file.exists():  # another worker finished it while we waited
            return torch.load(cache_file, weights_only=True)
        paths = hybrid_sample(
            build_process(process_config),
            times,
            batch_size,
            substeps=substeps,
            generator=make_generator(seed, times.device),
        )
        temporary_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
        torch.save(paths, temporary_file)
        temporary_file.replace(cache_file)
    return paths


def add_noise(paths, standard_deviation, seed):
    """Add N(0, standard_deviation^2) noise.

    `seed` is the dataset's seed; the noise uses seed + NOISE_SEED_OFFSET.
    """
    return paths + standard_deviation * torch.randn(
        paths.shape,
        dtype=paths.dtype,
        device=paths.device,
        generator=make_generator(seed + NOISE_SEED_OFFSET, paths.device),
    )
