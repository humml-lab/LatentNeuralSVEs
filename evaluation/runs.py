"""Loading and generation helpers for evaluating trained LatentNeuralSDE / LatentNeuralSVE runs.

These functions duplicate the relevant slices of each model's `forward` method
(context -> initial state -> SDE integration -> decode) but return the decoded
path instead of the training loss, and additionally expose *prior* (unconditional)
sampling, which `forward` does not provide.
"""

import pathlib

import numpy as np
import torch
import torchsde
import yaml

from utils import ENCODER_MAP, MODEL_MAP, PROCESS_MAP


def _seed_all(seed: int) -> None:
    """Seed both torch (init-state sampling) and numpy (torchsde's BrownianInterval
    draws its entropy from `np.random.randint`, not torch's RNG - see
    torchsde/_brownian/brownian_interval.py - so torch.manual_seed alone does not
    make sdeint's driving noise reproducible)."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def discover_all_runs(project_root: pathlib.Path) -> list[dict]:
    """List every run under `runs/` with a saved checkpoint, one row per run, no
    deduplication.

    Exposes every checkpoint's full config — including process hyperparameters
    (e.g. `hurst`, `n_components`) and `training.seed` — so the sweep evaluation can
    group and aggregate across seeds/hyperparameters instead of losing all but
    one run per process name.
    """
    rows = []
    for checkpoint in sorted((project_root / "runs").glob("*/model.pth")):
        run_dir = checkpoint.parent
        with open(run_dir / "config.yaml") as f:
            cfg = yaml.safe_load(f)
        active_process = cfg["active_process"]
        rows.append(
            {
                "run_dir": run_dir,
                "config": cfg,
                "model_type": cfg["model"].get("type", "sde"),
                "active_process": active_process,
                "process_config": cfg["processes"][active_process],
                "model_config": cfg["model"],
                "seed": cfg["training"].get("seed"),
                "training_steps": cfg["training"]["training_steps"],
            }
        )
    return rows


def load_run(
    run_dir: pathlib.Path,
    device: torch.device,
    checkpoint_path: pathlib.Path | None = None,
) -> dict:
    """Rebuild process, encoder and model from a run directory and load trained weights.

    By default loads `run_dir/model.pth` (the final, fully-trained weights).
    Pass `checkpoint_path` to load an intermediate checkpoint instead (see
    `run_dir/checkpoints/step_*.pth`, written by `train.py` at
    `training.checkpoint_fractions` of training) - everything else about the
    run (process, architecture, config) is unchanged, only the weights differ.
    """
    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)

    model_config = config["model"]
    active_process = config["active_process"]
    process_config = config["processes"][active_process]
    process = PROCESS_MAP[active_process](**process_config)
    observation_dimension = process_config["dimension"]

    context_dimension = model_config["context_dimension"]
    hidden_dimension = model_config["hidden_dimension"]
    encoder_type = model_config.get("encoder", "linear")
    encoder_class = ENCODER_MAP[encoder_type]
    if encoder_type == "linear":
        encoder = encoder_class(observation_dimension, context_dimension)
    else:
        encoder_hidden_dimension = model_config.get(
            "encoder_hidden_dimension", hidden_dimension
        )
        encoder = encoder_class(
            observation_dimension, encoder_hidden_dimension, context_dimension
        )

    model_type = model_config.get("type", "sde")
    model_class = MODEL_MAP[model_type]
    kwargs = {
        "encoder": encoder,
        "observation_dimension": observation_dimension,
        "latent_dimension": model_config["latent_dimension"],
        "context_dimension": context_dimension,
        "hidden_dimension": hidden_dimension,
    }
    if model_type == "sve":
        kwargs["n_components"] = model_config.get("n_components", 4)
        kwargs["gamma_min"] = model_config.get("gamma_min", 0.1)
        kwargs["gamma_max"] = model_config.get("gamma_max", 10.0)
    kwargs["observation_std"] = model_config.get("observation_std", 0.01)
    model = model_class(**kwargs).to(device)

    state_dict = torch.load(
        checkpoint_path or (run_dir / "model.pth"), map_location=device
    )
    model.load_state_dict(state_dict)
    model.eval()

    sde_config = config["sde"]
    time_steps = torch.linspace(
        sde_config["t0"], sde_config["t1"], sde_config["T_steps"] + 1, device=device
    )

    return {
        "run_dir": run_dir,
        "config": config,
        "model_type": model_type,
        "model": model,
        "process": process,
        "time_steps": time_steps,
    }


@torch.no_grad()
def sample_prior_observations(
    run: dict, batch_size: int, method: str = "euler", seed: int | None = None
) -> torch.Tensor:
    """Sample unconditional observation paths from the model's *prior* SDE/SVE (no data context).

    Returns the decoder mean, without observation noise added - matches
    `forecast`'s convention and `ground_truth["in_sample"]`/`ground_truth["extrapolation"]`
    (see `generate_ground_truth` in `sweep_evaluation.py`), which are also noiseless.
    Adding i.i.d. observation noise to only one side of a real-vs-generated
    comparison biases ACF/Wasserstein/Hurst metrics without adding any signal,
    since `observation_std` is a fixed, identical hyperparameter for every
    model being compared.

    `seed`, if given, reseeds the global RNG before sampling so repeated
    executions (or sde-vs-sve comparisons at a fixed seed) draw the same noise -
    without it, every call draws fresh Brownian increments and initial states, so
    metrics computed from this differ run-to-run purely from sampling noise, not
    genuine model differences.
    """
    if seed is not None:
        _seed_all(seed)
    model = run["model"]
    time_steps = run["time_steps"]
    dt = time_steps[1] - time_steps[0]

    initial_mean = model.initial_prior_mean.expand(batch_size, -1)
    initial_std = model.initial_prior_logstd.exp().expand(batch_size, -1)
    initial_state = initial_mean + initial_std * torch.randn_like(initial_mean)

    if run["model_type"] == "sde":
        latent_path = torchsde.sdeint(
            model,
            initial_state,
            time_steps,
            method=method,
            dt=dt,
            names={"drift": "prior_drift", "diffusion": "diffusion"},
        )
    else:
        state_path = torchsde.sdeint(
            model,
            initial_state,
            time_steps,
            method=method,
            dt=dt,
            names={"drift": "prior_drift", "diffusion": "diffusion"},
        )
        T, B, _ = state_path.shape
        latent_path = state_path.view(
            T, B, model.n_components, model.latent_dimension
        ).sum(dim=2)

    return model.decoder(latent_path)


@torch.no_grad()
def forecast(
    run: dict,
    observations: torch.Tensor,
    split_index: int,
    method: str = "euler",
    time_steps: torch.Tensor | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Condition on observations[:split_index+1] (posterior), then
    free-run from the resulting latent state under the model's own *prior* dynamics
    for the rest of the horizon - no further context, no more data.

    Tests whether information picked up during conditioning actually persists in
    the latent state and shapes genuinely unconditional prediction afterwards -
    the capability a long-memory architecture (SVE) should have over a Markovian
    one (SDE), directly visible in observation space without needing a
    decoder-invariant diagnostic.

    `time_steps` defaults to `run["time_steps"]` (the run's own training-horizon
    grid), but can be given an extended grid instead - e.g. to condition on
    `[0, T]` and free-run out to `[0, 2T]` for an extrapolation check - as long
    as `observations` covers at least `time_steps[:split_index+1]`.

    Returns the decoder mean of one sampled latent path per batch element over
    the full horizon: posterior up to `split_index`, prior rollout (free run)
    from `split_index` onward.

    `seed`, if given, reseeds the global RNG before rollout for reproducibility
    across executions (see `sample_prior_observations`).
    """
    if seed is not None:
        _seed_all(seed)
    model = run["model"]
    if time_steps is None:
        time_steps = run["time_steps"]
    dt = time_steps[1] - time_steps[0]

    context_time_steps = time_steps[: split_index + 1]
    context_observations = observations[: split_index + 1]
    forecast_time_steps = time_steps[split_index:]

    context = model.encoder(context_observations, context_time_steps)
    model.contextualise(context_time_steps, context)

    initial_mean = model.initial_posterior_mean(context[0])
    initial_std = model.initial_posterior_logstd(context[0]).exp()
    initial_state = initial_mean + initial_std * torch.randn_like(initial_mean)

    if run["model_type"] == "sde":
        posterior_path = torchsde.sdeint(
            model,
            initial_state,
            context_time_steps,
            method=method,
            dt=dt,
            names={"drift": "posterior_drift", "diffusion": "diffusion"},
        )
        forecast_path = torchsde.sdeint(
            model,
            posterior_path[-1],
            forecast_time_steps,
            method=method,
            dt=dt,
            names={"drift": "prior_drift", "diffusion": "diffusion"},
        )
        latent_path = torch.cat([posterior_path[:-1], forecast_path], dim=0)
    else:
        posterior_state_path = torchsde.sdeint(
            model,
            initial_state,
            context_time_steps,
            method=method,
            dt=dt,
            names={"drift": "posterior_drift", "diffusion": "diffusion"},
        )
        forecast_state_path = torchsde.sdeint(
            model,
            posterior_state_path[-1],
            forecast_time_steps,
            method=method,
            dt=dt,
            names={"drift": "prior_drift", "diffusion": "diffusion"},
        )
        state_path = torch.cat([posterior_state_path[:-1], forecast_state_path], dim=0)
        T, B, _ = state_path.shape
        latent_path = state_path.view(
            T, B, model.n_components, model.latent_dimension
        ).sum(dim=2)

    return model.decoder(latent_path)


def sve_learned_kernel(
    run: dict, lags: torch.Tensor, scale: str = "shape"
) -> torch.Tensor:
    """The SVE's implied Volterra kernel K^n(t) = sum_i c_i * exp(-gamma_i * t),
    with c_i = model.weights and gamma_i = model.gammas, evaluated on `lags`.

    Only the shape of the learned kernel is identified, not its overall scale
    (Appendix A.4): rescaling the weights c_i -> lambda * c_i (lambda > 0) can
    be compensated by rescaling the drift and diffusion networks, leaving the
    law of the observations and the training loss unchanged. The raw
    (c_i, gamma_i) are therefore not comparable to a ground-truth `kernel_mu`
    in absolute terms.

    `scale` selects what's returned:
    - "shape" (default): the kernel normalized by its own value at the
      smallest lag, so it starts at 1; compares the decay shape, which is
      invariant under the rescaling above.
    - "decoder": the kernel multiplied by the mean absolute decoder weight,
      `|decoder_weight| * K^n(t)`. Its magnitude is still not identified,
      since the drift and diffusion networks can absorb the scale.
    - "raw": the unmodified (c_i, gamma_i) kernel, used for the kernel L2
      errors.
    """
    model = run["model"]
    if run["model_type"] != "sve":
        raise ValueError(
            f"sve_learned_kernel requires an sve run, got {run['model_type']!r}"
        )
    with torch.no_grad():
        gammas = model.gammas.detach().cpu()
        weights = model.weights.detach().cpu()
        lags = lags.detach().cpu()
        kernel = (weights[None, :] * torch.exp(-gammas[None, :] * lags[:, None])).sum(
            dim=1
        )

        if scale == "raw":
            return kernel
        elif scale == "decoder":
            decoder_scale = model.decoder.weight.detach().cpu().abs().mean()
            return decoder_scale * kernel
        elif scale == "shape":
            return kernel / kernel[0]
        else:
            raise ValueError(
                f"scale must be 'shape', 'decoder', or 'raw', got {scale!r}"
            )
