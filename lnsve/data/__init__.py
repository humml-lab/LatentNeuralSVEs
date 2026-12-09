"""Inputs of training and evaluation: simulated reference processes and real data.

- ``simulation``: random streams, observation grid, process registry, dataset cache,
  observation noise
- ``volterra``: hybrid Volterra sampler
- ``fractional_ornstein_uhlenbeck``, ``multi_timescale_ornstein_uhlenbeck``,
  ``rough_heston``: reference processes
- ``realized_volatility``: daily realized volatility (real data)
"""

from .realized_volatility import realized_volatility_windows
from .simulation import add_noise, make_generator, observation_times, reference_paths

__all__ = ["build_dataset", "make_generator", "observation_times"]


def build_dataset(config, split="train", noisy=False):
    """Paths of a split, clean or with observation noise.

    "train" and "test" lie on [0, T]; the evaluation "reference" on [0, 2T].
    noisy: add observation noise with standard deviation data.noise_standard_deviation
    (simulated data only; real data contain their measurement noise).
    """
    data_config, evaluation_config = config["data"], config.get("evaluation", {})
    if config["process"]["name"] == "realized_volatility":
        # Real data already contain their measurement noise: noisy is ignored.
        multiplier = (
            evaluation_config.get("horizon_multiplier", 2)
            if split == "reference"
            else 1
        )
        length = (data_config["number_of_observations"] - 1) * multiplier + 1
        return realized_volatility_windows(config["process"], split, length)
    if split == "train":
        batch_size = data_config.get("number_of_training_paths", 2048)
        seed = data_config.get("training_seed", 1234)
        horizon_multiplier = 1
    elif split == "test":
        batch_size = data_config.get("number_of_test_paths", 512)
        seed = data_config.get("test_seed", 9876)
        horizon_multiplier = 1
    elif split == "reference":
        batch_size = evaluation_config.get("number_of_reference_paths", 8192)
        seed = evaluation_config.get("reference_seed", 314159)
        horizon_multiplier = evaluation_config.get("horizon_multiplier", 2)
    else:
        raise ValueError("split must be 'train', 'test' or 'reference'")
    times = observation_times(
        data_config["horizon"],
        data_config["number_of_observations"],
        horizon_multiplier,
    )
    paths = reference_paths(
        config["process"],
        times,
        batch_size,
        seed,
        substeps=data_config.get("reference_substeps", 4),
        directory=evaluation_config.get("cache_directory", "cache"),
    )
    noise_standard_deviation = data_config["noise_standard_deviation"] if noisy else 0.0
    if noise_standard_deviation:
        return add_noise(paths, noise_standard_deviation, seed)
    return paths
