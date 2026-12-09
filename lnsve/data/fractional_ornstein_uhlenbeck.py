"""Fractional Ornstein-Uhlenbeck process (fractional kernel, additive noise)."""

import math

import torch


class FractionalOrnsteinUhlenbeck:
    """dY = -theta X dt + sigma dW with K(u) = u^(alpha - 1) / Gamma(alpha).

    Paper symbols: H = hurst_index, alpha = kernel_exponent = H + 1/2,
    theta = mean_reversion_speed, sigma = volatility. H = 1/2 is the classical
    Ornstein-Uhlenbeck process.
    """

    def __init__(
        self,
        hurst_index=0.1,
        mean_reversion_speed=1.0,
        volatility=1.0,
        dimension=1,
        initial_value=1.0,
    ):
        if (
            not 0 < hurst_index <= 0.5
            or mean_reversion_speed < 0
            or volatility < 0
            or dimension < 1
        ):
            raise ValueError(
                "FractionalOrnsteinUhlenbeck requires 0 < hurst_index <= 0.5, "
                "mean_reversion_speed >= 0, volatility >= 0 and dimension >= 1"
            )
        self.mean_reversion_speed, self.volatility = mean_reversion_speed, volatility
        self.hurst_index, self.kernel_exponent = hurst_index, hurst_index + 0.5
        self.dimension, self.initial_value = dimension, float(initial_value)

    def kernel(self, lags):
        return lags ** (self.kernel_exponent - 1) / math.gamma(self.kernel_exponent)

    def coefficients(self, state):
        return -self.mean_reversion_speed * state, torch.full_like(
            state, self.volatility
        )
