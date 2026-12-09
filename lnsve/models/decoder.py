"""Linear Gaussian decoder x = A z + b + eps, eps ~ N(0, diag(s^2))."""

import torch
from torch import nn
from torch.nn import functional


class LinearGaussianDecoder(nn.Module):
    """Observation model p(x | z) = N(x; A z + b, diag(s^2)) with state-independent noise.

    A (observation_dimension x latent_dimension) and b are learned. The noise
    standard deviation s is fixed (default: the noise level of the data) or
    learned as s = minimum + softplus(raw) >= minimum, as Assumption Observation (ii) requires.
    """

    def __init__(
        self,
        latent_dimension,
        observation_dimension,
        noise_standard_deviation,
        learn_noise=False,
        minimum_noise_standard_deviation=1e-3,
    ):
        super().__init__()
        initial = torch.broadcast_to(
            torch.as_tensor(noise_standard_deviation, dtype=torch.get_default_dtype()),
            (observation_dimension,),
        ).clone()
        if (
            min(latent_dimension, observation_dimension) < 1
            or not torch.all(initial > minimum_noise_standard_deviation)
            or minimum_noise_standard_deviation <= 0
        ):
            raise ValueError(
                "LinearGaussianDecoder requires positive dimensions and "
                "noise_standard_deviation > minimum_noise_standard_deviation > 0"
            )
        # nn.Linear holds A (weight) and b (bias); created right after the encoder.
        self.linear = nn.Linear(latent_dimension, observation_dimension)
        self.learn_noise = learn_noise
        self.minimum_noise_standard_deviation = minimum_noise_standard_deviation
        if learn_noise:
            # Inverse of s = minimum + softplus(raw): raw = log(expm1(s - minimum)).
            self.raw_noise_standard_deviation = nn.Parameter(
                torch.log(torch.expm1(initial - minimum_noise_standard_deviation))
            )
        else:
            self.register_buffer("fixed_noise_standard_deviation", initial)

    @property
    def noise_standard_deviation(self):
        """s, shape (observation_dimension,)."""
        if self.learn_noise:
            return self.minimum_noise_standard_deviation + functional.softplus(
                self.raw_noise_standard_deviation
            )
        return self.fixed_noise_standard_deviation

    def forward(self, latent):
        """Decoded mean A z + b (noise-free) for latent values of shape (..., latent_dimension)."""
        return self.linear(latent)

    def sample(self, latent, generator=None):
        """Noisy observations A z + b + s * N(0, I) for latent paths."""
        mean = self.forward(latent)
        return mean + self.noise_standard_deviation * torch.randn(
            mean.shape, device=mean.device, dtype=mean.dtype, generator=generator
        )

    def log_likelihood(self, observations, latent):
        """sum over times and coordinates of log N(x; A z + b, diag(s^2)), one value per path.

        observations (time, batch, observation_dimension), latent (time, batch, latent_dimension)
        -> (batch,)
        """
        # No argument validation: a diverged (non-finite) latent path gives a non-finite
        # log-likelihood, which training detects, instead of an error inside Normal.
        distribution = torch.distributions.Normal(
            self.forward(latent), self.noise_standard_deviation, validate_args=False
        )
        return distribution.log_prob(observations).sum(dim=(0, 2))
