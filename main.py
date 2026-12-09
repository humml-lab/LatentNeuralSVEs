"""Train the sweep of the paper: latent SVE vs. latent SDE across the reference
processes, a shared capacity axis and seeds, all driven by configs/config_sweep.yaml.

"Capacity" is matched between model types: the SVE gets n_components = capacity
(latent_dimension left at the process's own observation dimension), the SDE gets
latent_dimension = capacity * dimension, so both reach the same total Markovian state
size at a given grid point.

Each run is written to runs/<run_name>/ (config.yaml, model.pth, checkpoints/,
TensorBoard events), with a `run_meta` key (process_label, capacity, sweep_batch) in
its config.yaml so figures/make_figures.py can find and group the runs of a sweep.
Every run uses one CPU thread, as for the paper, so the results do not depend on
--workers.

Usage:
    python main.py --workers 8                      # all 240 runs (~6-7 h with 8 workers)
    python main.py --processes rough_heston_h0.1 --capacities 4 --seeds 0
    python main.py --model-types sve --training-steps 500 --skip-existing
"""

import argparse
import copy
import itertools
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from train import train


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/config_sweep.yaml")
    parser.add_argument(
        "--processes",
        type=str,
        nargs="+",
        default=None,
        help="Subset of configs[processes] labels to sweep (default: all).",
    )
    parser.add_argument(
        "--capacities",
        type=int,
        nargs="+",
        default=None,
        help="Override sweep.capacities.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None, help="Override sweep.seeds."
    )
    parser.add_argument(
        "--model-types",
        type=str,
        nargs="+",
        choices=["sve", "sde"],
        default=None,
        help="Default: both sve and sde.",
    )
    parser.add_argument(
        "--training-steps",
        type=int,
        default=None,
        help="Override sweep.training_steps for every run.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a grid cell if runs/<run_name>/model.pth already exists.",
    )
    parser.add_argument(
        "--sweep-batch",
        type=str,
        default=None,
        help=(
            "Batch label written into run_meta.sweep_batch. Default: a fresh "
            "timestamp. Pass an existing label together with --skip-existing to "
            "complete an interrupted sweep."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Runs trained in parallel, each on one CPU thread (default: 1).",
    )
    return parser.parse_args()


def build_run_config(
    base_config, process_label, capacity, seed, model_type, training_steps, sweep_batch
):
    process_entry = copy.deepcopy(base_config["processes"][process_label])
    active_process = process_entry.pop("process_class")
    dimension = process_entry["dimension"]

    model_config = copy.deepcopy(base_config["model"])
    model_config["type"] = model_type
    if model_type == "sve":
        model_config["n_components"] = capacity
        model_config["latent_dimension"] = dimension
    else:
        model_config["latent_dimension"] = capacity * dimension

    training_config = copy.deepcopy(base_config["training"])
    training_config["training_steps"] = training_steps
    training_config["seed"] = seed

    run_name = f"{sweep_batch}_{process_label}_{model_type}_cap{capacity}_seed{seed}"

    return {
        "model": model_config,
        "training": training_config,
        "sde": copy.deepcopy(base_config["sde"]),
        "active_process": active_process,
        "processes": {active_process: process_entry},
        "run_meta": {
            "process_label": process_label,
            "capacity": capacity,
            "sweep_batch": sweep_batch,
        },
        "run_name": run_name,
    }


def train_run(config):
    """Train one run on one CPU thread; return None or the error of a failed run."""
    torch.set_num_threads(1)
    try:
        train(config)
    except Exception as error:  # noqa: BLE001  one failed run must not stop the others
        print(f"  FAILED: {config['run_name']}: {error!r}")
        return config["run_name"], repr(error)
    return None


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        base_config = yaml.safe_load(f)

    sweep_cfg = base_config["sweep"]
    processes = args.processes or list(base_config["processes"].keys())
    capacities = args.capacities or sweep_cfg["capacities"]
    seeds = args.seeds or sweep_cfg["seeds"]
    model_types = args.model_types or ["sve", "sde"]
    training_steps = args.training_steps or sweep_cfg["training_steps"]

    sweep_batch = args.sweep_batch or (
        datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S") + "_sweep"
    )
    print(f"Sweep batch: {sweep_batch}")

    grid = list(itertools.product(processes, capacities, seeds, model_types))
    print(
        f"{len(grid)} runs: {len(processes)} processes x {len(capacities)} capacities "
        f"x {len(seeds)} seeds x {len(model_types)} model types, {args.workers} workers"
    )

    configs = []
    for run, (process_label, capacity, seed, model_type) in enumerate(grid, start=1):
        config = build_run_config(
            base_config,
            process_label,
            capacity,
            seed,
            model_type,
            training_steps,
            sweep_batch,
        )
        if (
            args.skip_existing
            and (Path("runs") / config["run_name"] / "model.pth").exists()
        ):
            print(f"[{run}/{len(grid)}] skip (exists): {config['run_name']}")
            continue
        configs.append(config)

    if args.workers == 1:
        results = [train_run(config) for config in configs]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(train_run, configs))
    failures = [result for result in results if result is not None]

    print(
        f"\nSweep batch {sweep_batch} done: {len(configs) - len(failures)}/{len(configs)} succeeded."
    )
    if failures:
        print(f"{len(failures)} failed:")
        for run_name, error in failures:
            print(f"  {run_name}: {error}")


# Needed: the worker processes import this module again (spawn on macOS) and must
# not start the sweep themselves.
if __name__ == "__main__":
    main()
