import warnings
from abc import abstractmethod

import torch
from torch import nn


class VolterraProcess(nn.Module):
    """
    Base class for Stochastic Volterra Equations (SVEs):

    X_t = xi * g(t) + int_0^t K_mu(t-s) * mu(s, X_s) ds + int_0^t K_sigma(t-s) * sigma(s, X_s) dB_s

    Solved via the Volterra Euler-Maruyama scheme (Zhang 2008):

        X_{t_n} = xi * g(t_n) + sum_{j=0}^{n-1} K_mu(t_n - t_j) * mu(t_j, X_{t_j}) * dt + sum_{j=0}^{n-1} K_sigma(t_n - t_j) * sigma(t_j, X_{t_j}) * dW_j

    This direct scheme is O(N^2) in the number of time steps, since every step sums over the full history.

    Subclasses must implement: kernel_mu, kernel_sigma, mu, sigma, g.
    """

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.dimension = dimension

    @abstractmethod
    def kernel_mu(self, lags: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def kernel_sigma(self, lags: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def mu(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def sigma(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def g(self, time: torch.Tensor) -> torch.Tensor:
        pass

    @torch.no_grad()
    def sample_batch(
        self,
        time_steps: torch.Tensor,
        xi: torch.Tensor | None = None,
        batch_size: int = 16,
        noise_std: float = 0.0,
    ) -> torch.Tensor:

        dt = time_steps[1] - time_steps[0]
        device = time_steps.device
        dtype = time_steps.dtype

        if xi is None:
            xi = torch.ones(batch_size, self.dimension, device=device, dtype=dtype)
        else:
            if batch_size != xi.shape[0]:
                warnings.warn(
                    f"Both `xi` and `batch_size` were provided; "
                    f"`batch_size` ({batch_size}) is overwritten to match "
                    f"`xi`'s batch dimension ({xi.shape[0]}).",
                    stacklevel=2,
                )
            xi = xi.to(device=device, dtype=dtype)
            batch_size = xi.shape[0]

        # Pre-generate all Brownian increments dW_j = W_{t_{j+1}} - W_{t_j}
        # Shape: (N-1, batch, dim)
        dW = (
            torch.randn(
                len(time_steps) - 1,
                batch_size,
                self.dimension,
                device=device,
                dtype=dtype,
            )
            * dt.sqrt()
        )

        # Allocate path and cached coefficient storage
        X = torch.zeros(
            len(time_steps), batch_size, self.dimension, device=device, dtype=dtype
        )
        mu_cache = torch.zeros(
            len(time_steps), batch_size, self.dimension, device=device, dtype=dtype
        )
        sigma_cache = torch.zeros(
            len(time_steps), batch_size, self.dimension, device=device, dtype=dtype
        )

        # --- Initial step ---
        X[0] = xi * self.g(time_steps[0])
        mu_cache[0] = self.mu(time_steps[0], X[0])
        sigma_cache[0] = self.sigma(time_steps[0], X[0])

        # --- Euler-Maruyama loop ---
        for n in range(1, len(time_steps)):
            # Lags from current time to all past times: t_n - t_j, j=0,...,n-1
            lags = time_steps[n] - time_steps[:n]  # (n,)

            # Kernel values broadcast over (batch, dimension): (n, 1, 1)
            k_mu = self.kernel_mu(lags).view(n, 1, 1)
            k_sigma = self.kernel_sigma(lags).view(n, 1, 1)

            # Riemann sum for drift integral
            drift = (k_mu * mu_cache[:n] * dt).sum(dim=0)  # (batch, dimension)

            # Ito sum for diffusion integral
            diffusion = (k_sigma * sigma_cache[:n] * dW[:n]).sum(
                dim=0
            )  # (batch, dimension)

            X[n] = xi * self.g(time_steps[n]) + drift + diffusion

            # Cache coefficients at new state to avoid recomputation
            mu_cache[n] = self.mu(time_steps[n], X[n])
            sigma_cache[n] = self.sigma(time_steps[n], X[n])

        if noise_std is not None:
            X = X + noise_std * torch.randn_like(X)

        return X
