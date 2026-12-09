"""Evaluation of trained runs (prior samples against reference paths, held-out ELBO),
the learning-curve points during training and the reports of an experiment."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import experiment_configs, variant_overrides
from ..data import build_dataset, make_generator, observation_times
from ..models import build_model
from . import metrics

AUTOCORRELATION_LAGS = np.arange(1, 161)  # ACF error over lags Delta, ..., 160 Delta
HURST_LAGS = np.arange(4, 33)  # Hurst fit over lags 4 Delta, ..., 32 Delta

EVALUATION_SEED = 5678  # prior samples; + 2: held-out ELBO (the same for every run)
NUMBER_OF_PRIOR_SAMPLES = 512


def sample_metrics(samples, reference, times, rough=True):
    """ACF error, W1 and (rough processes) Hurst error of samples against reference paths.

    samples, reference (time, path, coordinate) on the regular grid `times` of one
    window, without observation noise.
    """
    times = np.asarray(times, dtype=float)
    time_step = times[1] - times[0]
    # rtol admits the float32 rounding of long grids (~1e-4 relative at T = 4)
    if not np.allclose(np.diff(times), time_step, rtol=1e-3, atol=0):
        raise ValueError("lag-based metrics need equally spaced times")
    reference_autocorrelation = metrics.autocorrelation(reference, AUTOCORRELATION_LAGS)
    results = {
        "acf_error": float(
            np.abs(
                metrics.autocorrelation(samples, AUTOCORRELATION_LAGS)
                - reference_autocorrelation
            ).mean()
        ),
        "wasserstein": float(metrics.wasserstein_over_time(samples, reference).mean()),
    }
    if rough:
        physical_lags = HURST_LAGS * time_step
        estimate = metrics.hurst_estimate(
            metrics.structure_function(samples, HURST_LAGS), physical_lags
        )
        target = metrics.hurst_estimate(
            metrics.structure_function(reference, HURST_LAGS), physical_lags
        )
        results.update(
            hurst=estimate, reference_hurst=target, hurst_error=abs(estimate - target)
        )
    return results


CHECKPOINT_VERSION = 1  # format of the saved model files of this code


def load_run(path, device="cpu"):
    """Config, trained model (evaluation mode) and training step of a run.

    path: a run directory (reads model.pth) or a checkpoint file, e.g. an
    intermediate one from checkpoints/.
    """
    path = Path(path)
    checkpoint_file = path / "model.pth" if path.is_dir() else path
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"{checkpoint_file}: checkpoint version {checkpoint.get('version')}, "
            f"expected {CHECKPOINT_VERSION}"
        )
    config = checkpoint["config"]
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return config, model, checkpoint["step"]


@torch.no_grad()
def held_out_elbo(model, times, observations, *, substeps, generator, batch_size=64):
    """ELBO of every observed path (KL weight one, one posterior sample), in batches.

    observations (time, path, dimension), with observation noise.
    Returns one ELBO per path (on the CPU); divide by len(times) for nats per observation.
    """
    elbos = []
    for start in range(0, observations.shape[1], batch_size):
        terms = model(
            times,
            observations[:, start : start + batch_size],
            substeps=substeps,
            generator=generator,
        )
        elbos.append(terms["elbo"].cpu())
    return torch.cat(elbos)


HELD_OUT_SEED_OFFSET = 30_000  # posterior paths of the learning-curve ELBO
PRIOR_SAMPLE_SEED_OFFSET = 40_000  # prior samples of the learning curves


def learning_curve_point(model, config, times, noisy_test, clean_test):
    """Held-out ELBO per observation and prior metrics on a small fixed test subset.

    The same random streams at every evaluation, so the curves show the model's
    progress and not sampling noise. Independent of the training's streams.
    """
    seed, substeps = config["training"]["seed"], config["solver"]["substeps"]
    device = noisy_test.device
    elbo = held_out_elbo(
        model,
        times,
        noisy_test,
        substeps=substeps,
        generator=make_generator(seed + HELD_OUT_SEED_OFFSET, device),
    )
    samples = model.sample(
        times,
        clean_test.shape[1],
        substeps=substeps,
        generator=make_generator(seed + PRIOR_SAMPLE_SEED_OFFSET, device),
        observation_noise=config["process"]["name"] == "realized_volatility",
    )
    # The training's float32 grid, as in an earlier version of this code (its spacing enters the Hurst fit).
    prior_metrics = sample_metrics(
        samples,
        clean_test,
        times.to(noisy_test.dtype),
        rough=config["process"]["name"] == "realized_volatility"
        or "hurst_index" in config["process"],
    )
    return {"elbo": elbo.mean().item() / len(times), **prior_metrics}


def evaluate_run(path, device="cpu"):
    """Metrics of a trained run.

    Prior paths (no observation noise) against the reference on the training
    window [0, T] (train_*) and the extrapolation window [T, 2T] (extrapolation_*);
    held-out ELBO per observation on the noisy test paths.
    """
    config, model, _ = load_run(path, device)
    data = config["data"]
    substeps = config["solver"]["substeps"]
    number_of_observations = data["number_of_observations"]
    times = observation_times(
        data["horizon"],
        number_of_observations,
        config["evaluation"]["horizon_multiplier"],
    )
    row = {}

    # Prior paths against the reference, on both windows (they share the time T).
    # Real data are noisy measurements: their samples get the learned observation
    # noise, and a burn-in removes the artificial common start of all prior paths.
    real_data = config["process"]["name"] == "realized_volatility"
    burn_in_multiplier = config["evaluation"]["burn_in_multiplier"]
    burn_in = (number_of_observations - 1) * burn_in_multiplier
    sample_times = observation_times(
        data["horizon"],
        number_of_observations,
        config["evaluation"]["horizon_multiplier"] + burn_in_multiplier,
    )
    samples = model.sample(
        sample_times,
        NUMBER_OF_PRIOR_SAMPLES,
        substeps=substeps,
        generator=make_generator(EVALUATION_SEED, device),
        observation_noise=real_data,
    )[burn_in:]
    reference = build_dataset(config, "reference")
    rough = real_data or "hurst_index" in config["process"]
    windows = {
        "train": slice(0, number_of_observations),
        "extrapolation": slice(number_of_observations - 1, len(times)),
    }
    for window_name, window in windows.items():
        results = sample_metrics(
            samples[window], reference[window], times[window], rough
        )
        row.update({f"{window_name}_{key}": value for key, value in results.items()})

    # Held-out ELBO per observation on the noisy test paths.
    test = build_dataset(config, "test", noisy=True)
    elbos = (
        held_out_elbo(
            model,
            times[:number_of_observations],
            test,
            substeps=substeps,
            generator=make_generator(EVALUATION_SEED + 2, device),
        )
        / number_of_observations
    )
    row["elbo"] = float(elbos.mean())
    row["elbo_standard_error"] = float(elbos.std() / np.sqrt(len(elbos)))
    return row


def grid_columns(config, overrides):
    """The columns that identify a run in the reports besides its name: variant,
    the variant's overrides and the grid values.

    overrides: variant_overrides(experiment), the overrides of each variant.
    """
    run = config["run"]
    return {"variant": run["variant"], **overrides[run["variant"]], **run["swept"]}


def evaluate_experiment(
    experiment, runs_directory="runs", reports_directory="reports", device="cpu"
):
    """Write the reports of an experiment, e.g. evaluate_experiment("rough_heston_capacity").

    reports/<experiment>.csv: one row per run with run, status, variant, the
    variant's overrides, the grid values and the metrics of evaluate_run.
    Finished runs (done.txt) are evaluated; diverged runs (diverged.txt) keep a
    row with empty metrics; pending runs are left out with a warning.
    reports/<experiment>_learning_curves.csv: see learning_curves.
    Call it after the sweep has finished. Returns the paths of both files.
    """
    configs = experiment_configs(experiment)
    overrides = variant_overrides(experiment)
    rows = []
    for config in configs:
        directory = Path(runs_directory) / config["run"]["name"]
        if (directory / "done.txt").exists():
            status, results = "done", evaluate_run(directory, device)
        elif (directory / "diverged.txt").exists():
            status, results = "diverged", {}
        else:
            continue  # pending
        rows.append(
            {
                "run": config["run"]["name"],
                "status": status,
                **grid_columns(config, overrides),
                **results,
            }
        )
    if len(rows) < len(configs):
        print(
            f"{experiment}: {len(configs) - len(rows)} of {len(configs)} runs "
            "pending, left out",
            flush=True,
        )
    name = Path(experiment).stem
    reports = Path(reports_directory)
    reports.mkdir(parents=True, exist_ok=True)
    report_file = reports / f"{name}.csv"
    pd.DataFrame(rows).to_csv(report_file, index=False)
    learning_curves_file = reports / f"{name}_learning_curves.csv"
    learning_curves(experiment, runs_directory).to_csv(
        learning_curves_file, index=False
    )
    return report_file, learning_curves_file


def learning_curves(experiment, runs_directory="runs"):
    """The evaluation.csv of every finished run (done.txt), stacked, with run,
    variant, the variant's overrides and the grid values in front."""
    overrides = variant_overrides(experiment)
    curves = []
    for config in experiment_configs(experiment):
        directory = Path(runs_directory) / config["run"]["name"]
        if (directory / "done.txt").exists():
            # round_trip: the floats exactly as written (the default parser is not exact)
            curve = pd.read_csv(
                directory / "evaluation.csv", float_precision="round_trip"
            )
            identity = {"run": config["run"]["name"], **grid_columns(config, overrides)}
            curves.append(curve.assign(**identity)[[*identity, *curve.columns]])
    return pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
