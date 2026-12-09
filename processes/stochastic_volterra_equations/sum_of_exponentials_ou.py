import math

import torch

from .base import VolterraProcess


class SumOfExponentialsOrnsteinUhlenbeckProcess(VolterraProcess):
    """
    Mean-reverting Volterra process whose kernel is EXACTLY a finite sum of
    exponentials:

        K(t) = sum_{i=1}^{n} c_i * exp(-gamma_i * t)

        X_t = xi + int_0^t K(t-s) * (-theta * X_s) ds
                 + int_0^t K(t-s) * sigma dB_s

    This is the same finite-sum-of-exponentials family the SVE model uses for
    its own kernel (LatentNeuralSVE.log_gammas / log_weights), so the process
    lies in the model class whenever the model has at least n_components
    factors (Appendix B.1). Uses n_components exponentials with rates
    log-spaced between gamma_min and gamma_max and weights 1/n_components
    unless given.
    """

    def __init__(
        self,
        n_components: int = 4,
        gamma_min: float = 0.1,
        gamma_max: float = 10.0,
        weights: list[float] | None = None,
        theta: float = 1.0,
        sigma: float = 1.0,
        dimension: int = 1,
    ):
        super().__init__(dimension=dimension)
        self.n_components = n_components
        self.theta = theta
        self.sigma_val = sigma

        gammas = torch.logspace(
            math.log10(gamma_min), math.log10(gamma_max), n_components
        )
        self.register_buffer("gammas", gammas)

        if weights is None:
            weights_tensor = torch.full((n_components,), 1.0 / n_components)
        else:
            if len(weights) != n_components:
                raise ValueError(
                    f"weights must have length n_components ({n_components}), "
                    f"got {len(weights)}"
                )
            weights_tensor = torch.as_tensor(weights, dtype=torch.get_default_dtype())
        self.register_buffer("weights", weights_tensor)

    def kernel_mu(self, lags: torch.Tensor) -> torch.Tensor:
        """Sum-of-exponentials kernel: sum_i c_i * exp(-gamma_i * (t-s))."""
        exponent = -torch.outer(lags, self.gammas.to(lags))
        return (self.weights.to(lags) * exponent.exp()).sum(dim=-1)

    def kernel_sigma(self, lags: torch.Tensor) -> torch.Tensor:
        """Sum-of-exponentials kernel: sum_i c_i * exp(-gamma_i * (t-s))."""
        return self.kernel_mu(lags)

    def mu(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Mean-reverting drift: -theta * X_t."""
        return -self.theta * state

    def sigma(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Constant diffusion: sigma."""
        return self.sigma_val * torch.ones_like(state)

    def g(self, time: torch.Tensor) -> torch.Tensor:
        """Constant initial scaling: g(t) = 1."""
        return torch.ones(1, dtype=time.dtype, device=time.device)
