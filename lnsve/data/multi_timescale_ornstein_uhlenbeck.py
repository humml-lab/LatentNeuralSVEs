"""Multi-timescale Ornstein-Uhlenbeck process (sum-of-exponentials kernel)."""

import numpy as np
import torch


class MultiTimescaleOrnsteinUhlenbeck:
    """dY = -theta X dt + sigma dW with K(u) = sum_j c_j exp(-gamma_j u).

    Paper symbols: c_j = weights, gamma_j = rates (geometric between
    minimum_rate and maximum_rate), theta = mean_reversion_speed, sigma = volatility.
    """

    def __init__(
        self,
        number_of_components=3,
        minimum_rate=0.5,
        maximum_rate=20.0,
        weights=None,
        mean_reversion_speed=1.0,
        volatility=1.0,
        dimension=1,
        initial_value=1.0,
    ):
        if weights is None:
            weights = np.full(number_of_components, 1 / number_of_components)
        weights = np.asarray(weights, dtype=float)
        if (
            number_of_components < 1
            or not 0 < minimum_rate <= maximum_rate
            or weights.shape != (number_of_components,)
            or np.any(weights <= 0)
            or mean_reversion_speed < 0
            or volatility < 0
            or dimension < 1
        ):
            raise ValueError(
                "MultiTimescaleOrnsteinUhlenbeck requires number_of_components >= 1, "
                "0 < minimum_rate <= maximum_rate, number_of_components positive weights, "
                "mean_reversion_speed >= 0, volatility >= 0 and dimension >= 1"
            )
        self.mean_reversion_speed, self.volatility = mean_reversion_speed, volatility
        self.kernel_exponent = None  # not a power kernel: cell integrals by quadrature
        self.rates = np.geomspace(minimum_rate, maximum_rate, number_of_components)
        self.weights = weights
        self.dimension, self.initial_value = dimension, float(initial_value)

    def kernel(self, lags):
        return (self.weights * np.exp(-np.asarray(lags)[..., None] * self.rates)).sum(
            -1
        )

    def coefficients(self, state):
        return -self.mean_reversion_speed * state, torch.full_like(
            state, self.volatility
        )
