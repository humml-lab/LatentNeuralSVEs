import math
import torch

from .base import VolterraProcess


class RoughHeston(VolterraProcess):
    """
    Rough Heston volatility model (El Euch & Rosenbaum 2018):

        V_t = xi + (1/Gamma(1-alpha)) * int_0^t (t-s)^{-alpha} * lambda*(theta - V_s) ds
                 + (lambda*nu/Gamma(1-alpha)) * int_0^t (t-s)^{-alpha} * sqrt(|V_s|) dB_s

    Hurst index H = 0.5 - alpha, so alpha in (0, 0.5) gives H in (0, 0.5) (rough).
    The kernel (t-s)^{-alpha} is singular but completely monotone (Appendix B.1).
    """

    def __init__(
        self,
        alpha: float = 0.4,  # singularity exponent: H = 0.5 - alpha
        lam: float = 1.0,  # mean reversion speed
        theta: float = 0.04,  # long-run variance
        nu: float = 0.3,  # vol of vol
        dimension: int = 1,
    ):
        super().__init__(dimension=dimension)
        self.alpha = alpha
        self.lam = lam
        self.theta = theta
        self.nu = nu
        self.gamma_factor = math.gamma(1.0 - alpha)

    @property
    def hurst(self) -> float:
        return 0.5 - self.alpha

    def kernel_mu(self, lags: torch.Tensor) -> torch.Tensor:
        """Singular power-law kernel: (t-s)^{-alpha} / Gamma(1-alpha)."""
        return lags.pow(-self.alpha) / self.gamma_factor

    def kernel_sigma(self, lags: torch.Tensor) -> torch.Tensor:
        """Singular power-law kernel: (t-s)^{-alpha} / Gamma(1-alpha)."""
        return lags.pow(-self.alpha) / self.gamma_factor

    def mu(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Mean-reverting drift: lambda * (theta - V_t)."""
        return self.lam * (self.theta - state)

    def sigma(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """CIR-type diffusion: lambda * nu * sqrt(|V_t|)."""
        return self.lam * self.nu * state.abs().sqrt()

    def g(self, time: torch.Tensor) -> torch.Tensor:
        """Constant initial scaling: g(t) = 1."""
        return torch.ones(1, dtype=time.dtype, device=time.device)
