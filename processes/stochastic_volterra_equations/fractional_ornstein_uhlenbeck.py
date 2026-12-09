import math

import torch

from .base import VolterraProcess


class FractionalOrnsteinUhlenbeckProcess(VolterraProcess):
    """
    Fractional Ornstein-Uhlenbeck (fOU) process of Riemann-Liouville Volterra type,
    with the power-law kernel acting on drift and diffusion (Appendix B.1):

        X_t = xi + int_0^t (t-s)^{H-0.5}/Gamma(H+0.5) * (-theta * X_s) ds
                 + int_0^t (t-s)^{H-0.5}/Gamma(H+0.5) * sigma * dW_s

    For H = 0.5: kernel = 1, recovers standard OU.
    For H > 0.5: kernel vanishes at 0 (smoother paths).
    For H < 0.5: kernel is singular at 0 (rough paths).

    """

    def __init__(
        self,
        hurst: float = 0.3,
        theta: float = 1.0,
        sigma: float = 1.0,
        dimension: int = 1,
    ):
        assert 0.0 < hurst < 1.0
        super().__init__(dimension=dimension)
        self.hurst = hurst
        self.theta = theta
        self.sigma_val = sigma
        self.exponent = self.hurst - 0.5  # positive (smooth) or negative (singular)
        self.gamma_factor = math.gamma(self.hurst + 0.5)

    def kernel_mu(self, lags: torch.Tensor) -> torch.Tensor:
        """Power-law kernel: (t-s)^{H-0.5} / Gamma(H+0.5)."""
        return lags.pow(self.exponent) / self.gamma_factor

    def kernel_sigma(self, lags: torch.Tensor) -> torch.Tensor:
        """Power-law kernel: (t-s)^{H-0.5} / Gamma(H+0.5)."""
        return lags.pow(self.exponent) / self.gamma_factor

    def mu(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Mean-reverting drift: -theta * X_t."""
        return -self.theta * state

    def sigma(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Constant diffusion: sigma."""
        return self.sigma_val * torch.ones_like(state)

    def g(self, time: torch.Tensor) -> torch.Tensor:
        """Constant initial scaling: g(t) = 1."""
        return torch.ones(1, dtype=time.dtype, device=time.device)
