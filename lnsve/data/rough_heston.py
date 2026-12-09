"""Rough Heston variance process (fractional kernel, square-root noise)."""

import math


class RoughHeston:
    """dY = lambda (theta - V+) dt + lambda nu sqrt(V+) dW, V+ = max(V, 0), fractional kernel.

    Paper symbols: H = hurst_index, alpha = kernel_exponent = H + 1/2,
    lambda = mean_reversion_speed, theta = long_run_variance,
    nu = volatility_of_volatility. Full truncation: discrete paths can be
    slightly negative.
    """

    def __init__(
        self,
        hurst_index=0.1,
        mean_reversion_speed=1.0,
        long_run_variance=0.04,
        volatility_of_volatility=0.3,
        dimension=1,
        initial_value=0.04,
    ):
        if (
            not 0 < hurst_index < 0.5
            or min(
                mean_reversion_speed,
                long_run_variance,
                volatility_of_volatility,
                initial_value,
            )
            < 0
            or dimension < 1
        ):
            raise ValueError(
                "RoughHeston requires 0 < hurst_index < 0.5, mean_reversion_speed, "
                "long_run_variance, volatility_of_volatility, initial_value >= 0 "
                "and dimension >= 1"
            )
        self.mean_reversion_speed = mean_reversion_speed
        self.long_run_variance = long_run_variance
        self.volatility_of_volatility = volatility_of_volatility
        self.hurst_index, self.kernel_exponent = hurst_index, hurst_index + 0.5
        self.dimension, self.initial_value = dimension, float(initial_value)

    def kernel(self, lags):
        return lags ** (self.kernel_exponent - 1) / math.gamma(self.kernel_exponent)

    def coefficients(self, state):
        positive_part = state.clamp_min(0)
        # (lambda * nu) * sqrt: keep this order, float products are not associative.
        return (
            self.mean_reversion_speed * (self.long_run_variance - positive_part),
            self.mean_reversion_speed
            * self.volatility_of_volatility
            * positive_part.sqrt(),
        )
