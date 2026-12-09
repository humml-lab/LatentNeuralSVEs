"""Aggregation and plotting helpers for the sde-vs-sve capacity sweep
(main.py + configs/config_sweep.yaml), used by figures/make_figures.py.

Builds on the single-run loaders in `runs.py` (`load_run`,
`sample_prior_observations`, `forecast`, `sve_learned_kernel`, ...) and the
metric functions in `metrics.py` - nothing here duplicates that logic, it
only adds the "many runs, grouped by (process, capacity, seed, model_type)"
layer on top.
"""

import pathlib
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluation import metrics, runs

# Sizing tuned to sit well inside a NeurIPS-style \documentclass[11pt]{article}
# figure (labels/titles close to body text size, ticks/legend a touch smaller).
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
    }
)

FIGURES_DIR = pathlib.Path(__file__).resolve().parents[1] / "figures"


def _slugify(text: str) -> str:
    """Turn a process label into a filesystem-safe, lowercase filename stem."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()


def _save_figure(fig: plt.Figure, filename: str) -> None:
    """Save `fig` as a vector PDF under `FIGURES_DIR/{filename}.pdf` (created
    on first use). PDF, not PNG, so figures drop straight into the LaTeX
    build without rasterization artifacts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{filename}.pdf", bbox_inches="tight")


_PROCESS_DISPLAY_NAMES = {
    "fractional_ou": "fractional OU",
    "sum_of_exponentials_ou": "sum of exponentials OU",
    "rough_heston": "rough Heston variance",
}


COLORS = {"true": "#54595F", "sde": "#2166AC", "sve": "#B2182B"}


def format_process_label(process_label: str) -> str:
    """Turn a config key like 'fractional_ou_h0.25' into 'Fractional OU (H=0.25)'."""
    match = re.match(r"^(.*)_h([0-9.]+)$", process_label)
    base, hurst = match.groups() if match else (process_label, None)
    name = _PROCESS_DISPLAY_NAMES.get(base, base.replace("_", " ").title())
    return f"{name} (H={hurst})" if hurst else name


_LABEL_ACRONYMS = {"acf": "ACF", "kl": "KL", "sve": "SVE", "sde": "SDE"}


def format_axis_label(text: str) -> str:
    """Turn an identifier like 'acf_error' or 'training step' into a plot-ready
    label: underscores become spaces, words are title-cased, and known
    acronyms (ACF, KL, SVE, SDE) are kept upper-case."""
    words = text.replace("_", " ").split()
    return " ".join(_LABEL_ACRONYMS.get(w.lower(), w.capitalize()) for w in words)


def discover_sweep_runs(
    project_root: pathlib.Path, batch: str | None = None
) -> list[dict]:
    """`runs.discover_all_runs`, filtered to runs written by main.py (i.e.
    that carry a `run_meta` key), optionally restricted to one `sweep_batch`.

    Each returned row additionally carries `process_label`, `capacity` and
    `sweep_batch` (from `run_meta`) alongside everything `discover_all_runs`
    already provides.
    """
    rows = []
    for row in runs.discover_all_runs(project_root):
        run_meta = row["config"].get("run_meta")
        if run_meta is None:
            continue
        if batch is not None and run_meta["sweep_batch"] != batch:
            continue
        rows.append(
            {
                **row,
                "process_label": run_meta["process_label"],
                "capacity": run_meta["capacity"],
                "sweep_batch": run_meta["sweep_batch"],
            }
        )
    return rows


def group_by_process(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["process_label"], []).append(row)
    return grouped


def _find_row(
    process_rows: list[dict], capacity: int, seed: int, model_type: str
) -> dict | None:
    for row in process_rows:
        if (
            row["capacity"] == capacity
            and row["seed"] == seed
            and row["model_type"] == model_type
        ):
            return row
    return None


def generate_ground_truth(
    process,
    t0: float,
    t1: float,
    T_steps: int,
    horizon_multiplier: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict:
    """Sample one batch of the true process over the extended horizon
    `[t0, horizon_multiplier * t1]`, seeded so it's reproducible and
    independent of any model's own RNG usage (training already completed by
    the time this runs).

    Returns dict with `time_steps` (extended grid), `paths` (full-horizon,
    noiseless), `split_index` (index of t1 on the extended grid),
    `in_sample` (paths[:split_index+1]), `extrapolation` (paths[split_index:]).
    """
    extended_t1 = horizon_multiplier * t1
    extended_T_steps = round(horizon_multiplier * T_steps)
    time_steps = torch.linspace(t0, extended_t1, extended_T_steps + 1, device=device)
    split_index = T_steps

    torch.manual_seed(seed)
    np.random.seed(seed)
    paths = process.sample_batch(time_steps, batch_size=batch_size)

    return {
        "time_steps": time_steps,
        "paths": paths,
        "split_index": split_index,
        "in_sample": paths[: split_index + 1],
        "extrapolation": paths[split_index:],
    }


def compute_run_metrics(
    run: dict,
    ground_truth: dict,
    process_label: str,
    lags: torch.Tensor,
    acf_max_lag: int,
    hurst_max_lag: int,
    eval_batch_size: int,
    seed: int | None = None,
) -> dict:
    """Metrics for one trained run against its (process_label, seed)'s shared ground truth:

    - ACF error (both), unconditional prior samples vs. in-sample ground truth
    - Hurst error (both, only for processes with a well-defined `hurst` attribute)
    - marginal Wasserstein (both), mean over time, unconditional vs. in-sample ground truth
    - kernel recovery (sve only, whenever the process exposes `kernel_mu`)
    - extrapolation ACF / marginal Wasserstein / Hurst (both, Hurst only for
      processes with a well-defined `hurst` attribute): condition on the
      in-sample ground truth, free-run to the ground truth's extended horizon,
      compare the [T, 2T] segment against the ground truth's own [T, 2T] segment

    `acf_max_lag` and `hurst_max_lag` are deliberately separate: acf_error /
    extrap_acf_error want a lag range wide enough to actually exercise the
    memory structure the models are being compared on (otherwise the window
    only covers the trivial short-range regime every model gets right, which
    flatters the comparison). hurst_error's structure-function fit instead
    needs to stay inside the *local* power-law scaling regime - past roughly
    the process's own relaxation time, MSD(lag) saturates and the log-log
    slope stops estimating H at all - so it wants a narrower window than ACF,
    chosen for estimator validity rather than for how the comparison looks.

    `seed`, if given, reseeds the model's own sampling (prior rollout and
    forecast rollout separately, so they don't draw identical noise) so
    repeated executions reproduce the same numbers - see
    `runs.sample_prior_observations`/`runs.forecast`.
    """
    process = run["process"]
    result = {}

    prior_paths = runs.sample_prior_observations(
        run, batch_size=eval_batch_size, seed=seed
    )
    result["acf_error"] = metrics.acf_error(
        ground_truth["in_sample"], prior_paths, max_lag=acf_max_lag
    )
    result["wasserstein_mean"] = float(
        metrics.wasserstein_over_time(ground_truth["in_sample"], prior_paths).mean()
    )

    if hasattr(process, "hurst"):
        result["hurst_error"] = metrics.hurst_error(
            ground_truth["in_sample"], prior_paths, max_lag=hurst_max_lag
        )

    if run["model_type"] == "sve" and hasattr(process, "kernel_mu"):
        true_kernel = process.kernel_mu(lags).detach().cpu().numpy()
        # scale="raw": the unnormalised mixture, so kernel_l2 / kernel_rel_l2
        # carry the scale ambiguity documented on sve_learned_kernel;
        # kernel_shape_error factors it out (Appendix B.5 and C.4).
        learned_kernel = runs.sve_learned_kernel(run, lags, scale="raw").numpy()
        kernel_errors = metrics.kernel_error(true_kernel, learned_kernel)
        result["kernel_l2"] = kernel_errors["kernel_l2"]
        result["kernel_rel_l2"] = kernel_errors["kernel_rel_l2"]
        result["kernel_shape_error"] = kernel_errors["kernel_shape_error"]

    split_index = ground_truth["split_index"]
    forecast_path = runs.forecast(
        run,
        ground_truth["in_sample"],
        split_index,
        time_steps=ground_truth["time_steps"],
        seed=None if seed is None else seed + 1,
    )
    forecast_extrapolation = forecast_path[split_index:]
    true_extrapolation = ground_truth["extrapolation"]
    result["extrap_acf_error"] = metrics.acf_error(
        true_extrapolation, forecast_extrapolation, max_lag=acf_max_lag
    )
    result["extrap_wasserstein_mean"] = float(
        metrics.wasserstein_over_time(true_extrapolation, forecast_extrapolation).mean()
    )

    if hasattr(process, "hurst"):
        result["extrap_hurst_error"] = metrics.hurst_error(
            true_extrapolation, forecast_extrapolation, max_lag=hurst_max_lag
        )

    return result


def discover_checkpoints(row: dict) -> list[tuple[int, pathlib.Path]]:
    """Every checkpoint available for one run, as `(step, path)` sorted by
    step: the intermediate ones under `run_dir/checkpoints/step_*.pth`
    (written by `train.py` at `training.checkpoint_fractions` of training)
    plus the final `model.pth` at `training_steps`.
    """
    run_dir = row["run_dir"]
    checkpoints = []
    checkpoints_dir = run_dir / "checkpoints"
    if checkpoints_dir.exists():
        for path in sorted(checkpoints_dir.glob("step_*.pth")):
            step = int(path.stem.split("_")[1])
            checkpoints.append((step, path))
    final_path = run_dir / "model.pth"
    if final_path.exists():
        checkpoints.append((row["training_steps"], final_path))
    return sorted(checkpoints, key=lambda c: c[0])


def evaluate_process(
    process_rows: list[dict],
    t0: float,
    t1: float,
    T_steps: int,
    horizon_multiplier: float,
    eval_batch_size: int,
    acf_max_lag_fraction: float,
    hurst_max_lag_fraction: float,
    n_kernel_lags: int,
    device: torch.device,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate every run in `process_rows` (all sharing one process_label)
    against per-seed ground truth generated fresh here.

    `acf_max_lag_fraction` / `hurst_max_lag_fraction` are separate fractions
    of `T_steps` - see `compute_run_metrics` for why ACF and Hurst want
    different lag windows.

    Returns (results_df, ground_truth_by_seed) - the results table (one row
    per run) and the shared ground-truth data (reused by the plotting
    functions below so the true-process curves match exactly what the
    metrics were computed against).
    """
    process_label = process_rows[0]["process_label"]
    seeds = sorted({row["seed"] for row in process_rows})

    reference_run = runs.load_run(process_rows[0]["run_dir"], device)
    process = reference_run["process"]

    acf_max_lag = int(acf_max_lag_fraction * T_steps)
    hurst_max_lag = int(hurst_max_lag_fraction * T_steps)
    lags = torch.linspace(1e-3, t1, n_kernel_lags, device=device)

    ground_truth_by_seed = {
        seed: generate_ground_truth(
            process, t0, t1, T_steps, horizon_multiplier, eval_batch_size, seed, device
        )
        for seed in seeds
    }

    records = []
    for row in process_rows:
        run = runs.load_run(row["run_dir"], device)
        # Same seed for sde/sve at a given (capacity, seed): common random numbers,
        # so eval-time sampling noise cancels in the sde-vs-sve comparison instead
        # of adding an extra, uncontrolled source of run-to-run variance on top of
        # it - see the seed argument's docstring on compute_run_metrics.
        run_metrics = compute_run_metrics(
            run,
            ground_truth_by_seed[row["seed"]],
            process_label,
            lags,
            acf_max_lag,
            hurst_max_lag,
            eval_batch_size,
            seed=row["seed"],
        )
        records.append(
            {
                "model_type": row["model_type"],
                "capacity": row["capacity"],
                "seed": row["seed"],
                **run_metrics,
            }
        )

    return pd.DataFrame(records), ground_truth_by_seed


def evaluate_process_over_training(
    process_rows: list[dict],
    t0: float,
    t1: float,
    T_steps: int,
    horizon_multiplier: float,
    eval_batch_size: int,
    acf_max_lag_fraction: float,
    hurst_max_lag_fraction: float,
    n_kernel_lags: int,
    device: torch.device,
) -> pd.DataFrame:
    """Like `evaluate_process`, but evaluates every available checkpoint of
    every run (not just the final weights), so metrics can be plotted as a
    function of training progress. Adds a `step` column; everything else
    matches `evaluate_process`'s `results_df`.

    `acf_max_lag_fraction` / `hurst_max_lag_fraction` are separate fractions
    of `T_steps` - see `compute_run_metrics` for why ACF and Hurst want
    different lag windows.

    Runs without a `checkpoints/` directory only yield their final-step row.
    """
    process_label = process_rows[0]["process_label"]
    seeds = sorted({row["seed"] for row in process_rows})

    reference_run = runs.load_run(process_rows[0]["run_dir"], device)
    process = reference_run["process"]

    acf_max_lag = int(acf_max_lag_fraction * T_steps)
    hurst_max_lag = int(hurst_max_lag_fraction * T_steps)
    lags = torch.linspace(1e-3, t1, n_kernel_lags, device=device)

    ground_truth_by_seed = {
        seed: generate_ground_truth(
            process, t0, t1, T_steps, horizon_multiplier, eval_batch_size, seed, device
        )
        for seed in seeds
    }

    records = []
    for row in process_rows:
        for step, checkpoint_path in discover_checkpoints(row):
            run = runs.load_run(row["run_dir"], device, checkpoint_path=checkpoint_path)
            run_metrics = compute_run_metrics(
                run,
                ground_truth_by_seed[row["seed"]],
                process_label,
                lags,
                acf_max_lag,
                hurst_max_lag,
                eval_batch_size,
                seed=row["seed"],
            )
            records.append(
                {
                    "model_type": row["model_type"],
                    "capacity": row["capacity"],
                    "seed": row["seed"],
                    "step": step,
                    **run_metrics,
                }
            )

    return pd.DataFrame(records)


def summarize_by_capacity(results_df: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std over seeds, rows = capacity, grouped by model_type."""
    metric_cols = [
        c for c in results_df.columns if c not in ("model_type", "capacity", "seed")
    ]
    return results_df.groupby(["model_type", "capacity"])[metric_cols].agg(
        ["mean", "std"]
    )


def plot_trajectories_by_capacity(
    process_rows: list[dict],
    ground_truth_by_seed: dict,
    process_label: str,
    capacities: list[int],
    eval_batch_size: int,
    device: torch.device,
):
    """One panel per capacity: true vs. sve vs. sde unconditional mean path,
    mean +/- std *across seeds* (each seed's own contribution is itself a
    mean over `eval_batch_size` sampled paths)."""
    seeds = sorted(ground_truth_by_seed.keys())
    ts = ground_truth_by_seed[seeds[0]]["time_steps"][
        : ground_truth_by_seed[seeds[0]]["split_index"] + 1
    ].cpu()

    true_seed_means = np.stack(
        [
            ground_truth_by_seed[seed]["in_sample"]
            .mean(dim=1)
            .squeeze(-1)
            .cpu()
            .numpy()
            for seed in seeds
        ]
    )
    true_mean, true_std = true_seed_means.mean(axis=0), true_seed_means.std(axis=0)

    fig, axes = plt.subplots(
        1,
        len(capacities),
        figsize=(4.5 * len(capacities), 4),
        sharey=True,
        squeeze=False,
    )
    for ax, capacity in zip(axes[0], capacities):
        ax.plot(ts, true_mean, color=COLORS["true"], linewidth=1.6, label="True")
        ax.fill_between(
            ts,
            true_mean - true_std,
            true_mean + true_std,
            color=COLORS["true"],
            alpha=0.15,
        )

        for model_type in ("sve", "sde"):
            seed_means = []
            for seed in seeds:
                row = _find_row(process_rows, capacity, seed, model_type)
                if row is None:
                    continue
                run = runs.load_run(row["run_dir"], device)
                paths = runs.sample_prior_observations(run, batch_size=eval_batch_size)
                seed_means.append(paths.mean(dim=1).squeeze(-1).detach().cpu().numpy())
            if not seed_means:
                continue
            seed_means = np.stack(seed_means)
            mean, std = seed_means.mean(axis=0), seed_means.std(axis=0)
            ax.plot(
                ts,
                mean,
                color=COLORS[model_type],
                linewidth=1.6,
                label=format_axis_label(model_type),
            )
            ax.fill_between(
                ts, mean - std, mean + std, color=COLORS[model_type], alpha=0.15
            )

        ax.set_title(f"Capacity = {capacity}")
        ax.set_xlabel("Time")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Process Value")
    axes[0][0].legend(frameon=False)
    fig.suptitle(
        f"Unconditional trajectories, mean +/- std over seeds — {format_process_label(process_label)}"
    )
    plt.tight_layout()
    _save_figure(fig, f"{_slugify(process_label)}_trajectories")
    plt.show()


def plot_kernel_by_capacity(
    process_rows: list[dict],
    process_label: str,
    capacities: list[int],
    lags: torch.Tensor,
    device: torch.device,
    scale: str = "shape",
):
    """One panel per capacity: true kernel vs. SVE learned kernel, mean +/- std across seeds.

    `scale` is passed through to `runs.sve_learned_kernel` - see its
    docstring: only the shape of the learned kernel is identified, not its
    overall scale. Default "shape" normalizes both the true and learned
    kernel by their own value at the smallest lag, comparing decay shape
    only. "decoder" multiplies the learned kernel by the mean absolute
    decoder weight (its magnitude is still not identified). "raw" plots the
    unmodified (c_i, gamma_i) kernel.
    """
    reference_run = runs.load_run(process_rows[0]["run_dir"], device)
    process = reference_run["process"]
    if not hasattr(process, "kernel_mu"):
        print(f"Skipping kernel plot: {process_label!r} has no kernel_mu.")
        return

    true_kernel = process.kernel_mu(lags).detach().cpu().numpy()
    if scale == "shape":
        true_kernel = true_kernel / true_kernel[0]
    seeds = sorted({row["seed"] for row in process_rows})

    fig, axes = plt.subplots(
        1,
        len(capacities),
        figsize=(4.5 * len(capacities), 4),
        sharey=True,
        squeeze=False,
    )
    for ax, capacity in zip(axes[0], capacities):
        ax.plot(
            lags.cpu(), true_kernel, color=COLORS["true"], linewidth=1.6, label="True"
        )

        learned_kernels = []
        for seed in seeds:
            row = _find_row(process_rows, capacity, seed, "sve")
            if row is None:
                continue
            run = runs.load_run(row["run_dir"], device)
            learned_kernels.append(
                runs.sve_learned_kernel(run, lags, scale=scale).numpy()
            )
        if learned_kernels:
            learned_kernels = np.stack(learned_kernels)
            mean, std = learned_kernels.mean(axis=0), learned_kernels.std(axis=0)
            ax.plot(
                lags.cpu(),
                mean,
                color=COLORS["sve"],
                linewidth=1.6,
                linestyle="--",
                label=format_axis_label("sve learned"),
            )
            ax.fill_between(
                lags.cpu(), mean - std, mean + std, color=COLORS["sve"], alpha=0.15
            )

        ax.set_title(f"Capacity = {capacity}")
        ax.set_xlabel("Time")
        ax.grid(alpha=0.3)
    ylabel = {
        "shape": r"Normalized Kernel $K^n(t)/K^n(t_{\min})$",
        "decoder": r"Decoder-Weighted Kernel $|w|\,K^n(t)$",
        "raw": r"Kernel $K^n(t)$",
    }[scale]
    axes[0][0].set_ylabel(ylabel)
    axes[0][0].legend(frameon=False)
    fig.suptitle(
        f"Volterra memory kernel ({scale}): true vs. learned, mean +/- std over seeds — {format_process_label(process_label)}"
    )
    plt.tight_layout()
    _save_figure(fig, f"{_slugify(process_label)}_kernel_{scale}")
    plt.show()


def plot_acf_by_capacity(
    process_rows: list[dict],
    ground_truth_by_seed: dict,
    process_label: str,
    capacities: list[int],
    max_lag: int,
    eval_batch_size: int,
    device: torch.device,
):
    """One panel per capacity: true vs. sve vs. sde ACF, mean +/- std across seeds."""
    seeds = sorted(ground_truth_by_seed.keys())
    lag_range = np.arange(max_lag + 1)
    # ACF lags are step counts; convert to real time (same grid the true
    # process was sampled on) so the x-axis matches the trajectory/kernel
    # plots instead of a step index.
    dt = float(
        ground_truth_by_seed[seeds[0]]["time_steps"][1]
        - ground_truth_by_seed[seeds[0]]["time_steps"][0]
    )
    lag_time = lag_range * dt

    true_seed_acfs = np.stack(
        [
            metrics.autocorrelation(
                ground_truth_by_seed[seed]["in_sample"], max_lag=max_lag
            )
            for seed in seeds
        ]
    )
    true_mean, true_std = true_seed_acfs.mean(axis=0), true_seed_acfs.std(axis=0)

    fig, axes = plt.subplots(
        1,
        len(capacities),
        figsize=(4.5 * len(capacities), 4),
        sharey=True,
        squeeze=False,
    )
    for ax, capacity in zip(axes[0], capacities):
        ax.plot(lag_time, true_mean, color=COLORS["true"], linewidth=1.6, label="True")
        ax.fill_between(
            lag_time,
            true_mean - true_std,
            true_mean + true_std,
            color=COLORS["true"],
            alpha=0.15,
        )

        for model_type in ("sve", "sde"):
            seed_acfs = []
            for seed in seeds:
                row = _find_row(process_rows, capacity, seed, model_type)
                if row is None:
                    continue
                run = runs.load_run(row["run_dir"], device)
                paths = runs.sample_prior_observations(run, batch_size=eval_batch_size)
                seed_acfs.append(metrics.autocorrelation(paths, max_lag=max_lag))
            if not seed_acfs:
                continue
            seed_acfs = np.stack(seed_acfs)
            mean, std = seed_acfs.mean(axis=0), seed_acfs.std(axis=0)
            ax.plot(
                lag_time,
                mean,
                color=COLORS[model_type],
                linewidth=1.6,
                label=format_axis_label(model_type),
            )
            ax.fill_between(
                lag_time, mean - std, mean + std, color=COLORS[model_type], alpha=0.15
            )

        ax.set_title(f"Capacity = {capacity}")
        ax.set_xlabel("Time")
        ax.axhline(0.0, color="black", linewidth=0.6)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Autocorrelation")
    axes[0][0].legend(frameon=False)
    fig.suptitle(
        f"Autocorrelation, mean +/- std over seeds — {format_process_label(process_label)}"
    )
    plt.tight_layout()
    _save_figure(fig, f"{_slugify(process_label)}_acf")
    plt.show()


def plot_metrics_over_training_by_capacity(
    results_df: pd.DataFrame,
    metrics: list[str],
    process_label: str,
    capacities: list[int],
):
    """Grid of panels, rows = `metrics`, columns = `capacities`: sve vs. sde
    metric as a function of training step, mean +/- std over seeds.

    Expects `results_df` from `evaluate_process_over_training`. Markers, not
    lines-only, since checkpoints are sparse.
    """
    n_rows, n_cols = len(metrics), len(capacities)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.5 * n_cols, 4 * n_rows),
        sharex="col",
        squeeze=False,
    )
    for i, metric in enumerate(metrics):
        for j, capacity in enumerate(capacities):
            ax = axes[i][j]
            for model_type in ("sve", "sde"):
                subset = results_df[
                    (results_df["capacity"] == capacity)
                    & (results_df["model_type"] == model_type)
                ]
                if subset.empty or metric not in subset.columns:
                    continue
                agg = subset.groupby("step")[metric].agg(["mean", "std"]).sort_index()
                ax.plot(
                    agg.index,
                    agg["mean"],
                    marker="o",
                    markersize=4,
                    color=COLORS[model_type],
                    linewidth=1.8,
                    label=format_axis_label(model_type),
                )
                ax.fill_between(
                    agg.index,
                    agg["mean"] - agg["std"],
                    agg["mean"] + agg["std"],
                    color=COLORS[model_type],
                    alpha=0.15,
                )

            if i == 0:
                ax.set_title(f"Capacity = {capacity}")
            if j == 0:
                ax.set_ylabel(format_axis_label(metric))
            if i == n_rows - 1:
                ax.set_xlabel(format_axis_label("training step"))
            ax.grid(alpha=0.3)
    axes[0][0].legend(frameon=False)
    fig.suptitle(
        f"Evaluation metrics over training, mean +/- std over seeds — "
        f"{format_process_label(process_label)}"
    )
    plt.tight_layout()
    _save_figure(fig, f"{_slugify(process_label)}_metrics_over_training")
    plt.show()
