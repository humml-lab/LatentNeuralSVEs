"""Run experiments: train every pending run in parallel, then write the reports.

python -m lnsve rough_heston_capacity --dry-run      # how many runs, how many still pending
python -m lnsve rough_heston_capacity markovian_control_capacity --workers 8    # train the pending runs, write reports/
(python -m lnsve.experiments ... is the same.) Restarting is always safe: finished
and diverged runs are skipped, interrupted and failed runs start again.
"""

import argparse
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from .config import experiment_configs
from .evaluation.evaluate import evaluate_experiment
from .train import train

RUNS = Path("runs")


def is_pending(config):
    """Neither finished (done.txt) nor diverged (diverged.txt): interrupted, failed
    or never started."""
    directory = RUNS / config["run"]["name"]
    return (
        not (directory / "done.txt").exists()
        and not (directory / "diverged.txt").exists()
    )


def train_run(config):
    """Train one run in a worker process.

    Returns None, or a message for a diverged run (a result, marked by diverged.txt)
    or a failed run (no marker, so it stays pending; error.txt holds the traceback).
    """
    torch.set_num_threads(1)  # one CPU core per worker
    directory = RUNS / config["run"]["name"]
    shutil.rmtree(directory, ignore_errors=True)  # leftovers of an earlier attempt
    try:
        train(config, RUNS)
    except Exception as error:  # noqa: BLE001  one run must not stop the others
        if (directory / "diverged.txt").exists():
            return f"diverged: {config['run']['name']}: {error}"
        if directory.exists():
            (directory / "error.txt").write_text(traceback.format_exc())
        return f"failed: {config['run']['name']}: {error}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    configs = [
        config for name in arguments.experiments for config in experiment_configs(name)
    ]
    pending = [config for config in configs if is_pending(config)]
    # Longest runs first, so no worker is left with a long run at the end.
    pending.sort(
        key=lambda config: (
            config["data"]["number_of_observations"] * config["solver"]["substeps"]
        ),
        reverse=True,
    )
    print(f"{len(configs)} runs, {len(pending)} to train", flush=True)
    if arguments.dry_run:
        return
    with ProcessPoolExecutor(arguments.workers) as pool:
        for message in pool.map(train_run, pending):
            if message:
                print(message, flush=True)
    for name in arguments.experiments:
        print("written:", *evaluate_experiment(name, RUNS), flush=True)


if __name__ == "__main__":
    main()
