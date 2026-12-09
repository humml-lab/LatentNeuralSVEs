"""Train one latent model run."""

import csv
import importlib.metadata
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

from .config import resolve_config
from .data import build_dataset, make_generator, observation_times
from .evaluation.evaluate import CHECKPOINT_VERSION, learning_curve_point
from .models import build_model


def git(*arguments):
    """Output of a git command in the repository root, or None without git."""
    try:
        return subprocess.run(
            ["git", *arguments], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def record_environment(directory):
    """Code version and installed packages of a run, so it can be reproduced.

    Writes git_diff.patch (uncommitted changes to tracked files, empty if none) and
    pip_freeze.txt (Python version, installed packages) to the run directory.
    Returns git_commit ("unknown" without git) and git_dirty (uncommitted changes or
    untracked files; None without git) for the run metadata.
    """
    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    (directory / "git_diff.patch").write_text(git("diff", "HEAD") or "")
    packages = sorted(
        {
            f"{distribution.metadata['Name']}=={distribution.version}"
            for distribution in importlib.metadata.distributions()
        }
    )
    (directory / "pip_freeze.txt").write_text(
        f"# Python {platform.python_version()}\n" + "\n".join(packages) + "\n"
    )
    return {
        "git_commit": commit.strip() if commit else "unknown",
        "git_dirty": None if status is None else bool(status.strip()),
    }


def start_run(config, output_directory="runs", device=None):
    """Seed, model, noisy training data and run directory of one run.

    The run directory gets config.yaml (resolved config with run metadata, incl.
    git commit), git_diff.patch and pip_freeze.txt.
    Returns the resolved config (with run metadata), the model, the observation
    times, the training observations (time, paths, dimension) and the run directory.
    """
    config = resolve_config(config)
    run = config.setdefault("run", {})
    run.setdefault("name", datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S_%f"))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(
        config["training"]["seed"]
    )  # fixes the initialization (build_model)
    model = build_model(config).to(device)
    data = config["data"]
    times = observation_times(data["horizon"], data["number_of_observations"])
    observations = build_dataset(config, "train", noisy=True)
    observations = observations.to(
        model.initial_value
    )  # the model's dtype and device, once
    run.update(
        device=str(device),
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        state_dimension=model.state_dimension,
    )
    directory = Path(output_directory) / run["name"]
    directory.mkdir(parents=True, exist_ok=False)
    run.update(record_environment(directory))
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return config, model, times, observations, directory


BATCH_SEED_OFFSET = 10_000  # random stream of the batch selection
PATH_SEED_OFFSET = 20_000  # random stream of the posterior paths' Brownian increments


def make_optimizer(model, training_config):
    """Adam; the learning rate decays by the factor learning_rate_decay after every step."""
    optimizer = torch.optim.Adam(
        model.parameters(), lr=training_config["learning_rate"]
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=training_config["learning_rate_decay"]
    )
    return optimizer, scheduler


def kullback_leibler_weight(step, training_config):
    """beta_k = min(1, k / K): linear from 0 to 1 over the first fraction of training, then 1."""
    annealing_steps = max(
        1,
        round(
            training_config["number_of_steps"]
            * training_config["kullback_leibler_annealing_fraction"]
        ),
    )
    return min(1.0, step / annealing_steps)


TRAINING_FIELDS = [
    "step",
    "loss",
    "log_likelihood",
    "kullback_leibler_divergence",
    "elbo_per_observation",
    "kullback_leibler_weight",
    "learning_rate",
    "maximum_control",
    "maximum_diffusion",
    "step_milliseconds",
    "gradient_norm",  # before clipping
]


def save_checkpoint(path, config, model, step):
    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "config": config,
            "model": model.state_dict(),
            "step": step,
        },
        path,
    )


EVALUATION_FIELDS = [
    "step",
    "wall_seconds",
    "elbo",
    "acf_error",
    "hurst_error",
    "wasserstein",
]


def train(config, output_directory="runs", device=None):
    """Train one run; writes training.csv, evaluation.csv, intermediate checkpoints,
    model.pth and, last, done.txt (the marker of a finished run).

    A non-finite loss or gradient stops the run with FloatingPointError, without
    model.pth; the run is marked with diverged.txt (a result: it gets a report row
    with empty metrics and is not repeated).
    """
    config, model, times, observations, directory = start_run(
        config, output_directory, device
    )
    training_config = config["training"]
    seed, number_of_steps = training_config["seed"], training_config["number_of_steps"]
    substeps = config["solver"]["substeps"]
    device = observations.device
    optimizer, scheduler = make_optimizer(model, training_config)
    batch_generator = make_generator(seed + BATCH_SEED_OFFSET, device)
    path_generator = make_generator(seed + PATH_SEED_OFFSET, device)
    checkpoint_steps = {
        round(fraction * number_of_steps)
        for fraction in training_config["checkpoint_fractions"]
        if 0 < fraction < 1
    }
    number_of_evaluation_paths = training_config["number_of_evaluation_paths"]
    noisy_test = build_dataset(config, "test", noisy=True)
    noisy_test = noisy_test[:, :number_of_evaluation_paths].to(observations)
    clean_test = build_dataset(config, "test")[:, :number_of_evaluation_paths]
    with (directory / "evaluation.csv").open("w", newline="") as evaluation_stream:
        csv.DictWriter(evaluation_stream, fieldnames=EVALUATION_FIELDS).writeheader()
    training_start = time.perf_counter()
    with (directory / "training.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRAINING_FIELDS)
        writer.writeheader()
        for step in range(1, number_of_steps + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            # One step: random batch, ELBO terms, annealed loss, clipped Adam update.
            indices = torch.randint(
                observations.shape[1],
                (training_config["batch_size"],),
                device=device,
                generator=batch_generator,
            )
            optimizer.zero_grad(set_to_none=True)
            model.coefficients.reset_maxima()
            terms = model(
                times,
                observations[:, indices],
                substeps=substeps,
                generator=path_generator,
            )
            log_likelihood = terms["log_likelihood"].mean()
            kullback_leibler_divergence = terms["kullback_leibler_divergence"].mean()
            weight = kullback_leibler_weight(step, training_config)
            loss = weight * kullback_leibler_divergence - log_likelihood
            if not torch.isfinite(loss):
                (directory / "diverged.txt").write_text(
                    f"non-finite loss at step {step}\n"
                )
                raise FloatingPointError(f"non-finite training loss at step {step}")
            loss.backward()
            try:
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    training_config["gradient_clipping"],
                    error_if_nonfinite=True,
                )
            except RuntimeError as error:
                (directory / "diverged.txt").write_text(
                    f"non-finite gradient at step {step}\n"
                )
                raise FloatingPointError(
                    f"non-finite gradient at step {step}"
                ) from error
            optimizer.step()
            model.project_parameters()
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            # Log the step; the maxima of |u| and sigma are taken before any clamping.
            writer.writerow(
                {
                    "step": step,
                    "loss": loss.item(),
                    "log_likelihood": log_likelihood.item(),
                    "kullback_leibler_divergence": kullback_leibler_divergence.item(),
                    "elbo_per_observation": (
                        log_likelihood - kullback_leibler_divergence
                    ).item()
                    / len(times),
                    "kullback_leibler_weight": weight,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "maximum_control": model.coefficients.maximum_control.item(),
                    "maximum_diffusion": model.coefficients.maximum_diffusion.item(),
                    "step_milliseconds": 1000 * (time.perf_counter() - start),
                    "gradient_norm": gradient_norm.item(),
                }
            )
            if step == 1 or step % training_config["log_interval"] == 0:
                stream.flush()
                print(
                    f"{config['run']['name']}: {step}/{number_of_steps}, "
                    f"ELBO/observation={(log_likelihood - kullback_leibler_divergence).item() / len(times):.4f}",
                    flush=True,
                )
            if step in checkpoint_steps:
                (directory / "checkpoints").mkdir(exist_ok=True)
                save_checkpoint(
                    directory / "checkpoints" / f"step_{step:06d}.pth",
                    config,
                    model,
                    step,
                )
            if (
                step % training_config["evaluation_interval"] == 0
                or step == number_of_steps
            ):
                point = learning_curve_point(
                    model, config, times, noisy_test, clean_test
                )
                point.update(
                    step=step, wall_seconds=time.perf_counter() - training_start
                )
                with (directory / "evaluation.csv").open(
                    "a", newline=""
                ) as evaluation_stream:
                    csv.DictWriter(
                        evaluation_stream,
                        fieldnames=EVALUATION_FIELDS,
                        extrasaction="ignore",
                    ).writerow(point)
    save_checkpoint(directory / "model.pth", config, model, number_of_steps)
    # Written last: a run without done.txt is pending, even if model.pth exists.
    (directory / "done.txt").write_text(
        f"finished at step {number_of_steps} after "
        f"{time.perf_counter() - training_start:.1f} s, "
        f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
    )
    return directory
