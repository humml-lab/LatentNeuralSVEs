"""Train one run: a latent SDE or latent SVE on fresh batches of a reference process.

Writes runs/<run_name>/: config.yaml, TensorBoard scalars (loss terms, KL weight,
learning rate) every log_interval steps, intermediate checkpoints and model.pth.
Called for every grid cell by main.py.
"""

import math
import os
from datetime import datetime, timezone

import numpy as np
import torch
import yaml
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from utils import ENCODER_MAP, PROCESS_MAP, LinearScheduler, build_model

# Intermediate checkpoints (fractions of training) for the learning curves.
DEFAULT_CHECKPOINT_FRACTIONS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def train(config):
    model_config = config["model"]
    training_config = config["training"]
    sde_config = config["sde"]

    # Build process
    active_process = config["active_process"]
    process_class = PROCESS_MAP[active_process]
    process = process_class(**config["processes"][active_process])
    observation_dimension = config["processes"][active_process]["dimension"]

    context_dimension = model_config["context_dimension"]
    hidden_dimension = model_config["hidden_dimension"]
    training_steps = training_config["training_steps"]
    log_interval = training_config["log_interval"]
    learning_rate = training_config["learning_rate"]
    batch_size = training_config["batch_size"]
    t0, t1, T_steps = sde_config["t0"], sde_config["t1"], sde_config["T_steps"]

    seed = training_config.get("seed")
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    model_type = model_config.get("type", "sde")
    run_name = config.get("run_name") or (
        datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        + f"_{model_type}_{active_process}"
    )
    run_directory = os.path.join("runs", run_name)
    os.makedirs(run_directory, exist_ok=True)
    with open(os.path.join(run_directory, "config.yaml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    writer = SummaryWriter(log_dir=run_directory)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build encoder
    encoder_type = model_config.get("encoder", "linear")
    encoder_class = ENCODER_MAP[encoder_type]
    encoder_hidden_dimension = model_config.get(
        "encoder_hidden_dimension", hidden_dimension
    )
    if encoder_type == "linear":
        encoder = encoder_class(observation_dimension, context_dimension).to(device)
    else:
        encoder = encoder_class(
            observation_dimension, encoder_hidden_dimension, context_dimension
        ).to(device)

    model = build_model(model_config, encoder, observation_dimension, device)

    kernel_params = [
        parameter
        for name, parameter in model.named_parameters()
        if name in ("log_gammas", "log_weights") and parameter.requires_grad
    ]
    other_params = [
        parameter
        for name, parameter in model.named_parameters()
        if name not in ("log_gammas", "log_weights")
    ]
    kernel_lr_multiplier = training_config.get("kernel_lr_multiplier", 10.0)
    optimiser = optim.Adam(
        [
            {"params": other_params, "lr": learning_rate},
            {"params": kernel_params, "lr": learning_rate * kernel_lr_multiplier},
        ]
    )
    lr_scheduler = optim.lr_scheduler.ExponentialLR(
        optimiser, gamma=training_config["lr_gamma"]
    )
    kl_anneal_iters = training_config.get(
        "kl_anneal_iters",
        int(training_config.get("kl_anneal_fraction", 0.5) * training_steps),
    )
    kl_scheduler = LinearScheduler(iters=kl_anneal_iters)
    time_steps = torch.linspace(t0, t1, T_steps + 1, device=device)

    checkpoint_fractions = training_config.get(
        "checkpoint_fractions", DEFAULT_CHECKPOINT_FRACTIONS
    )
    checkpoint_steps = sorted(
        {round(f * training_steps) for f in checkpoint_fractions if 0 < f < 1}
    )
    if checkpoint_steps:
        checkpoints_directory = os.path.join(run_directory, "checkpoints")
        os.makedirs(checkpoints_directory, exist_ok=True)

    for step in range(training_steps):
        model.train()
        optimiser.zero_grad()

        observations = process.sample_batch(
            time_steps, batch_size=batch_size, noise_std=model.observation_std
        )
        initial_kl, path_kl, likelihood = model(time_steps, observations)
        kl_weight = kl_scheduler.value
        loss = kl_weight * (initial_kl + path_kl) - likelihood

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=training_config["grad_clip"]
        )
        optimiser.step()
        if hasattr(model, "log_gammas"):
            model.log_gammas.data.clamp_(
                math.log(model.gamma_min), math.log(model.gamma_max)
            )
        lr_scheduler.step()
        kl_scheduler.step()

        if step % log_interval == 0:
            lr = optimiser.param_groups[0]["lr"]
            print(
                f"Step {step}: Loss = {loss.item():.4f}, "
                f"Likelihood = {likelihood.item():.4f}, "
                f"Initial KL = {initial_kl.item():.4f}, "
                f"Path KL = {path_kl.item():.4f}, "
                f"KL weight = {kl_weight:.3f}, "
                f"LR = {lr:.2e}"
            )
            writer.add_scalar("loss/total", loss.item(), step)
            writer.add_scalar("loss/likelihood", likelihood.item(), step)
            writer.add_scalar("loss/initial_kl", initial_kl.item(), step)
            writer.add_scalar("loss/path_kl", path_kl.item(), step)
            writer.add_scalar("optimiser/kl_weight", kl_weight, step)
            writer.add_scalar("optimiser/lr", lr, step)

        if step in checkpoint_steps:
            torch.save(
                model.state_dict(),
                os.path.join(checkpoints_directory, f"step_{step:06d}.pth"),
            )

    torch.save(model.state_dict(), os.path.join(run_directory, "model.pth"))
    writer.close()
    print(f"Run saved to {run_directory}")
