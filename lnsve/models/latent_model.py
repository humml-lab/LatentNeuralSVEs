"""Latent models: neural SVE (factors), neural SDE (baseline) and direct neural SVE."""

import torch
from torch import nn

from .decoder import LinearGaussianDecoder
from .encoder import BackwardRecurrentEncoder
from .kernels import ExponentialKernel, LinearDecay, NeuralKernel
from .networks import NeuralCoefficients
from .solvers import (
    EulerMaruyama,
    ExponentialFactorEuler,
    simulate_markovian_euler,
    simulate_volterra_euler,
)

SCHEMES = ("exponential_factor_euler", "euler_maruyama", "volterra_euler")


class LatentModel(nn.Module):
    """Latent model: encoder, linear Gaussian decoder, networks mu/sigma/u and a scheme.

    scheme "exponential_factor_euler": latent neural SVE (kernel: ExponentialKernel),
    "euler_maruyama": latent neural SDE (no kernel), "volterra_euler": direct
    latent neural SVE (kernel: NeuralKernel or ExponentialKernel).
    """

    def __init__(
        self,
        encoder,
        decoder,
        coefficients,
        kernel=None,
        *,
        scheme,
        initial_value=0.0,
        decay=None,
    ):
        super().__init__()
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        if (kernel is None) != (scheme == "euler_maruyama"):
            raise ValueError("the SVE schemes need a kernel, Euler-Maruyama none")
        if decay is not None and scheme != "euler_maruyama":
            raise ValueError("a linear decay is only defined for the latent SDE")
        # Parameter order encoder -> decoder -> coefficients -> kernel. (An earlier version
        # of this code listed the factor kernel's parameters first; gradient clipping sums in
        # parameter order, so latent SVE training differs from it in the last bits.)
        self.encoder = encoder
        self.decoder = decoder
        self.coefficients = coefficients
        self.kernel = kernel
        self.decay = decay
        self.scheme_name = scheme
        self.register_buffer(
            "initial_value",
            torch.full((coefficients.latent_dimension,), float(initial_value)),
        )

    @property
    def scheme(self):
        """The time-stepping scheme, built on demand with the current Z_0 buffer."""
        if self.scheme_name == "exponential_factor_euler":
            return ExponentialFactorEuler(self.kernel, self.initial_value)
        if self.scheme_name == "euler_maruyama":
            return EulerMaruyama(self.initial_value, self.decay)
        return None  # Volterra-Euler is a function of the full history, see simulate

    @property
    def state_dimension(self):
        """Markovian state dimension per path: n d (SVE), latent dimension (SDE); None (direct)."""
        if self.scheme_name == "exponential_factor_euler":
            return self.kernel.number_of_factors * self.coefficients.latent_dimension
        if self.scheme_name == "euler_maruyama":
            return self.coefficients.latent_dimension
        return None  # the direct SVE carries its full history

    def project_parameters(self):
        """Constraints after every optimizer step: rates back into [minimum_rate, maximum_rate]."""
        if hasattr(self.kernel, "project_rates"):
            self.kernel.project_rates()
        if self.decay is not None:
            self.decay.project_rates()

    def simulate(
        self,
        times,
        batch_size,
        *,
        encoding=None,
        substeps=1,
        initial_state=None,
        generator=None,
        increments=None,
    ):
        """Latent paths at `times`: posterior with an encoding, prior without (u = 0)."""
        options = {
            "encoding": encoding,
            "substeps": substeps,
            "initial_state": initial_state,
            "generator": generator,
            "increments": increments,
        }
        if self.scheme_name == "volterra_euler":
            return simulate_volterra_euler(
                self.kernel,
                self.coefficients,
                self.initial_value,
                times,
                batch_size,
                **options,
            )
        return simulate_markovian_euler(
            self.scheme, self.coefficients, times, batch_size, **options
        )

    def forward(self, times, observations, *, substeps=1, generator=None):
        """ELBO terms per path for one posterior sample, KL weight one.

        observations (time, batch, observation_dimension) at `times`
        -> {"log_likelihood", "kullback_leibler_divergence", "elbo"}, each (batch,)
        """
        observations = observations.to(
            self.initial_value
        )  # the model's dtype and device
        encoding = self.encoder(observations)
        simulation = self.simulate(
            times,
            observations.shape[1],
            encoding=encoding,
            substeps=substeps,
            generator=generator,
        )
        log_likelihood = self.decoder.log_likelihood(
            observations, simulation.latent_path
        )
        kullback_leibler_divergence = simulation.kullback_leibler_divergence
        return {
            "log_likelihood": log_likelihood,
            "kullback_leibler_divergence": kullback_leibler_divergence,
            "elbo": log_likelihood - kullback_leibler_divergence,
        }

    @torch.no_grad()
    def sample(
        self, times, batch_size, *, substeps=1, generator=None, observation_noise=False
    ):
        """Unconditional prior paths (u = 0) at `times`, decoded; noise-free unless observation_noise."""
        simulation = self.simulate(
            times, batch_size, substeps=substeps, generator=generator
        )
        if observation_noise:
            return self.decoder.sample(simulation.latent_path, generator=generator)
        return self.decoder(simulation.latent_path)

    @torch.no_grad()
    def forecast(self, times, observations, *, substeps=1, generator=None):
        """Condition on the observed prefix, then continue the same state under the prior.

        observations cover times[: split + 1]; returns decoded paths at all `times`.
        """
        observations = observations.to(
            self.initial_value
        )  # the model's dtype and device
        split = observations.shape[0] - 1
        if split < 1 or split >= len(times) - 1:
            raise ValueError("observations must cover a prefix of at least two times")
        prefix = self.simulate(
            times[: split + 1],
            observations.shape[1],
            encoding=self.encoder(observations),
            substeps=substeps,
            generator=generator,
        )
        future = self.simulate(
            times[split:],
            observations.shape[1],
            initial_state=prefix.final_state,
            substeps=substeps,
            generator=generator,
        )
        return self.decoder(torch.cat((prefix.latent_path[:-1], future.latent_path)))


def latent_neural_sve(
    observation_dimension,
    noise_standard_deviation,
    *,
    number_of_factors=4,
    minimum_rate,
    maximum_rate,
    hidden_dimension=16,
    encoder_hidden_dimension=16,
    context_dimension=16,
    control_bound=None,
    diffusion_bound=None,
    learn_noise=False,
    initial_value=0.0,
    markovian_control=False,
):
    """Latent neural SVE: d_Z = d_X, n factors per coordinate, exponential factor Euler.

    markovian_control: the posterior control sees the full factor state
    V = (V^1, ..., V^n) instead of the latent Z (an ablation of the variational
    family; drift and diffusion still see Z).
    """
    latent_dimension = observation_dimension  # d_Z = d_X
    # Creation order encoder -> decoder -> coefficients -> kernel fixes the random initialization.
    encoder = BackwardRecurrentEncoder(
        observation_dimension, encoder_hidden_dimension, context_dimension
    )
    decoder = LinearGaussianDecoder(
        latent_dimension, observation_dimension, noise_standard_deviation, learn_noise
    )
    coefficients = NeuralCoefficients(
        latent_dimension,
        context_dimension,
        hidden_dimension,
        control_bound,
        diffusion_bound,
        control_state_dimension=(
            number_of_factors * observation_dimension if markovian_control else None
        ),
    )
    kernel = ExponentialKernel(number_of_factors, minimum_rate, maximum_rate)
    return LatentModel(
        encoder,
        decoder,
        coefficients,
        kernel,
        scheme="exponential_factor_euler",
        initial_value=initial_value,
    )


def latent_neural_sde(
    observation_dimension,
    noise_standard_deviation,
    *,
    number_of_factors=4,
    hidden_dimension=16,
    encoder_hidden_dimension=16,
    context_dimension=16,
    control_bound=None,
    diffusion_bound=None,
    learn_noise=False,
    initial_value=0.0,
    shared_noise=False,
    linear_decay=False,
    minimum_rate=None,
    maximum_rate=None,
):
    """Latent neural SDE baseline with state dimension n d, matched to a latent SVE with n factors.

    shared_noise: one d-dimensional Brownian motion drives all n d coordinates, each
    with its own diffusion sigma_k, and the control u lives in R^d (ladder S1).
    linear_decay: drift -Gamma X + mu(t, X) with learnable rates in
    [minimum_rate, maximum_rate], integrated exactly (ladder S2).
    """
    if linear_decay and (minimum_rate is None or maximum_rate is None):
        raise ValueError("linear_decay needs minimum_rate and maximum_rate")
    latent_dimension = number_of_factors * observation_dimension
    encoder = BackwardRecurrentEncoder(
        observation_dimension, encoder_hidden_dimension, context_dimension
    )
    decoder = LinearGaussianDecoder(
        latent_dimension, observation_dimension, noise_standard_deviation, learn_noise
    )
    coefficients = NeuralCoefficients(
        latent_dimension,
        context_dimension,
        hidden_dimension,
        control_bound,
        diffusion_bound,
        noise_dimension=observation_dimension if shared_noise else None,
    )
    # Created after all other parts (and deterministic): their initialization is unchanged.
    decay = (
        LinearDecay(
            number_of_factors, observation_dimension, minimum_rate, maximum_rate
        )
        if linear_decay
        else None
    )
    return LatentModel(
        encoder,
        decoder,
        coefficients,
        scheme="euler_maruyama",
        initial_value=initial_value,
        decay=decay,
    )


def latent_neural_direct_sve(
    observation_dimension,
    noise_standard_deviation,
    *,
    horizon,
    kernel_hidden_dimension=16,
    hidden_dimension=16,
    encoder_hidden_dimension=16,
    context_dimension=16,
    control_bound=None,
    diffusion_bound=None,
    learn_noise=False,
    initial_value=0.0,
):
    """Direct latent neural SVE: d_Z = d_X, kernel network, Volterra-Euler."""
    latent_dimension = observation_dimension  # d_Z = d_X
    encoder = BackwardRecurrentEncoder(
        observation_dimension, encoder_hidden_dimension, context_dimension
    )
    decoder = LinearGaussianDecoder(
        latent_dimension, observation_dimension, noise_standard_deviation, learn_noise
    )
    coefficients = NeuralCoefficients(
        latent_dimension,
        context_dimension,
        hidden_dimension,
        control_bound,
        diffusion_bound,
    )
    kernel = NeuralKernel(horizon, kernel_hidden_dimension)
    return LatentModel(
        encoder,
        decoder,
        coefficients,
        kernel,
        scheme="volterra_euler",
        initial_value=initial_value,
    )
