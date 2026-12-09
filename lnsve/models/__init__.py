"""Latent models and their parts.

- ``kernels``: n-factor kernel K^(n) (ExponentialKernel), kernel network (NeuralKernel),
  linear decay of the latent SDE (LinearDecay, not a kernel)
- ``networks``: drift mu, diffusion sigma, control u (NeuralCoefficients)
- ``encoder``: backward GRU encoding e_t and its interpolation onto the solver grid
- ``decoder``: linear Gaussian observation model (LinearGaussianDecoder)
- ``solvers``: exponential factor Euler, Euler-Maruyama, Volterra-Euler
- ``latent_model``: LatentModel and the builders of the three model classes

``build_model(config)`` creates the model of a resolved config with its builder.
"""

from .latent_model import (
    LatentModel,
    latent_neural_direct_sve,
    latent_neural_sde,
    latent_neural_sve,
)

__all__ = [
    "LatentModel",
    "build_model",
    "latent_neural_direct_sve",
    "latent_neural_sde",
    "latent_neural_sve",
]


def build_model(config):
    """The model of a resolved config, created by its builder.

    The caller sets the random seed first (torch.manual_seed(training.seed)): the
    builder creates the parts in a fixed order, which fixes the initialization.
    """
    model, data = config["model"], config["data"]
    # The likelihood's s: the model's own value if set (misspecified noise),
    # otherwise the noise level of the data.
    likelihood_noise_standard_deviation = (
        data["noise_standard_deviation"]
        if model.get("noise_standard_deviation") is None
        else model["noise_standard_deviation"]
    )
    arguments = (config["process"]["dimension"], likelihood_noise_standard_deviation)
    shared = {
        key: model[key]
        for key in (
            "hidden_dimension",
            "encoder_hidden_dimension",
            "context_dimension",
            "control_bound",
            "diffusion_bound",
            "learn_noise",
            "initial_value",
        )
    }
    if model["type"] == "latent_neural_sve":
        return latent_neural_sve(
            *arguments,
            number_of_factors=model["number_of_factors"],
            minimum_rate=model["minimum_rate"],
            maximum_rate=model["maximum_rate"],
            # .get: configs of runs from before this option still load
            markovian_control=model.get("markovian_control", False),
            **shared,
        )
    if model["type"] == "latent_neural_sde":
        return latent_neural_sde(
            *arguments,
            number_of_factors=model["number_of_factors"],
            # .get: configs of runs from before these options (older runs) still load
            shared_noise=model.get("shared_noise", False),
            linear_decay=model.get("linear_decay", False),
            minimum_rate=model["minimum_rate"],  # None unless linear_decay
            maximum_rate=model["maximum_rate"],
            **shared,
        )
    return latent_neural_direct_sve(
        *arguments,
        horizon=data["horizon"],
        kernel_hidden_dimension=model["kernel_hidden_dimension"],
        **shared,
    )
