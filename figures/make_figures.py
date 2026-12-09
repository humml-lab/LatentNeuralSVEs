"""All tables and figures of the workshop paper, computed from the trained runs in runs/.

    venv/bin/python figures/make_figures.py                          # both parts
    venv/bin/python figures/make_figures.py --part tables            # Tables 1-3, Figures 5-12
    venv/bin/python figures/make_figures.py --part learning-curves   # Figures 1-4 (~10 min)

By default it evaluates the reference sweep (see README); after training your own sweep
with main.py, pass its batch name (printed at the start of the sweep) with
--table-sweep and --learning-curve-sweep. Figures are written to figures/*.pdf. The "# %%" cells can also be
run one by one in VS Code's interactive window.
"""

# %% Settings
import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")  # write files only; the evaluation code calls plt.show()

PROJECT_ROOT = (
    pathlib.Path(__file__).resolve().parents[1]
    if "__file__" in globals()
    else pathlib.Path.cwd()
)
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml

from evaluation import sweep_evaluation

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument(
    "--part", choices=["tables", "learning-curves", "all"], default="all"
)
parser.add_argument(
    "--table-sweep",
    default="2026-12-03_18-09-55_sweep",
    help="sweep batch of the final models (default: the reference sweep, see README)",
)
parser.add_argument(
    "--learning-curve-sweep",
    default="2026-12-03_18-09-55_sweep",
    help="sweep batch with intermediate checkpoints (default: the reference sweep)",
)
arguments = parser.parse_args(args=[] if "ipykernel" in sys.modules else None)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(PROJECT_ROOT / "configs" / "config_sweep.yaml") as f:
    sweep_config = yaml.safe_load(f)

T0, T1, T_STEPS = (
    sweep_config["sde"]["t0"],
    sweep_config["sde"]["t1"],
    sweep_config["sde"]["T_steps"],
)
HORIZON_MULTIPLIER = sweep_config["sweep"]["extrapolation_horizon_multiplier"]
EVAL_BATCH_SIZE = sweep_config["sweep"]["eval_batch_size"]
# Deliberately different: acf_error/extrap_acf_error/the ACF plot need a wide
# lag window to actually exercise the memory structure being compared, while
# hurst_error's log-log structure-function fit is only valid in the *local*
# scaling regime - past roughly the process's own relaxation time, MSD(lag)
# saturates and the slope stops estimating H. See compute_run_metrics in
# evaluation/sweep_evaluation.py.
ACF_MAX_LAG_FRACTION = 0.8  # 160 of 200 time steps, tables and learning curves alike
HURST_MAX_LAG_FRACTION = 0.04
N_KERNEL_LAGS = 200


def load_sweep(batch):
    """The runs of one sweep batch, grouped by process."""
    all_sweep_rows = sweep_evaluation.discover_sweep_runs(PROJECT_ROOT)
    if not all_sweep_rows:
        raise RuntimeError(
            f"No sweep runs found under {PROJECT_ROOT / 'runs'}. Run `python main.py` first."
        )
    sweep_rows = [row for row in all_sweep_rows if row["sweep_batch"] == batch]
    grouped = sweep_evaluation.group_by_process(sweep_rows)
    print(f"batch = {batch!r}, {len(sweep_rows)} runs across {len(grouped)} processes")
    for process_label, rows in grouped.items():
        capacities = sorted({row["capacity"] for row in rows})
        seeds = sorted({row["seed"] for row in rows})
        model_types = sorted({row["model_type"] for row in rows})
        print(
            f"  {process_label:<24} capacities={capacities} seeds={seeds} model_types={model_types}"
        )
    return grouped


# %% Part 1: tables, trajectories, kernels and autocorrelation of the final models
if arguments.part in ("tables", "all"):
    grouped = load_sweep(arguments.table_sweep)

    for process_label, process_rows in grouped.items():
        print(f"\n{'=' * 80}\n{process_label}\n{'=' * 80}")

        capacities = sorted({row["capacity"] for row in process_rows})
        acf_max_lag = int(ACF_MAX_LAG_FRACTION * T_STEPS)

        results_df, ground_truth_by_seed = sweep_evaluation.evaluate_process(
            process_rows,
            T0,
            T1,
            T_STEPS,
            HORIZON_MULTIPLIER,
            EVAL_BATCH_SIZE,
            ACF_MAX_LAG_FRACTION,
            HURST_MAX_LAG_FRACTION,
            N_KERNEL_LAGS,
            device,
        )

        print(sweep_evaluation.summarize_by_capacity(results_df).to_string())

        sweep_evaluation.plot_trajectories_by_capacity(
            process_rows,
            ground_truth_by_seed,
            process_label,
            capacities,
            EVAL_BATCH_SIZE,
            device,
        )

        lags = torch.linspace(1e-3, T1, N_KERNEL_LAGS, device=device)
        # Top panels "shape" (normalized decay shape), bottom panels "decoder"
        # (kernel times the decoder weight); only the shape is identified, see
        # runs.sve_learned_kernel.
        sweep_evaluation.plot_kernel_by_capacity(
            process_rows, process_label, capacities, lags, device, scale="shape"
        )
        sweep_evaluation.plot_kernel_by_capacity(
            process_rows, process_label, capacities, lags, device, scale="decoder"
        )

        sweep_evaluation.plot_acf_by_capacity(
            process_rows,
            ground_truth_by_seed,
            process_label,
            capacities,
            acf_max_lag,
            EVAL_BATCH_SIZE,
            device,
        )

# %% Part 2: learning curves from the intermediate checkpoints
if arguments.part in ("learning-curves", "all"):
    grouped = load_sweep(arguments.learning_curve_sweep)

    for process_label, process_rows in grouped.items():
        print(f"\n{'=' * 80}\n{process_label}\n{'=' * 80}")
        capacities = sorted({row["capacity"] for row in process_rows})

        over_training_df = sweep_evaluation.evaluate_process_over_training(
            process_rows,
            T0,
            T1,
            T_STEPS,
            HORIZON_MULTIPLIER,
            EVAL_BATCH_SIZE,
            ACF_MAX_LAG_FRACTION,
            HURST_MAX_LAG_FRACTION,
            N_KERNEL_LAGS,
            device,
        )

        metrics_to_plot = [
            m for m in ("acf_error", "hurst_error") if m in over_training_df.columns
        ]
        if metrics_to_plot:
            sweep_evaluation.plot_metrics_over_training_by_capacity(
                over_training_df, metrics_to_plot, process_label, capacities
            )
