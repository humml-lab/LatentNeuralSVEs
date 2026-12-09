"""Real data: daily realized volatility, cut into overlapping windows that serve as paths."""

import numpy as np
import pandas as pd
import torch


def load_realized_volatility(file):
    """Daily realized volatility from a CSV with the columns date and realized_volatility."""
    series = pd.read_csv(file, index_col="date", parse_dates=True)[
        "realized_volatility"
    ]
    if series.isna().any() or (series <= 0).any():
        raise ValueError(f"{file}: realized volatility must be positive and complete")
    return series


def standardized_log(series, training_end):
    """Log volatility, standardized with the mean and standard deviation of the training period.

    Only training data enter the standardization, so nothing about the test
    period leaks into training.
    """
    log_series = np.log(series)
    training = log_series[log_series.index <= training_end]
    return (log_series - training.mean()) / training.std()


def cut_windows(values, length, stride):
    """Overlapping windows of `length` consecutive values, one starting every `stride` values.

    values (time,) -> tensor (length, number of windows, 1), float64.
    """
    starts = range(0, len(values) - length + 1, stride)
    if len(starts) == 0:
        raise ValueError(
            f"a window of {length} values does not fit into {len(values)} values"
        )
    windows = np.stack([values[start : start + length] for start in starts], axis=1)
    return torch.tensor(windows[:, :, None], dtype=torch.float64)


def realized_volatility_windows(process_config, split, length):
    """Windows of standardized log realized volatility for one split.

    "train": windows inside the training period (up to training_end);
    "test" and "reference": windows inside the test period (after training_end).
    process_config: {"file", "training_end", "window_stride", ...}
    """
    training_end = pd.Timestamp(process_config["training_end"])
    series = standardized_log(
        load_realized_volatility(process_config["file"]), training_end
    )
    if split == "train":
        period = series[series.index <= training_end]
    elif split in ("test", "reference"):
        period = series[series.index > training_end]
    else:
        raise ValueError("split must be 'train', 'test' or 'reference'")
    return cut_windows(period.to_numpy(), length, process_config["window_stride"])
