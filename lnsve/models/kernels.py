"""Memory kernels: n-factor kernel K^(n) and the kernel network of the direct SVE.

Also LinearDecay, the linear drift part of the latent SDE with linear decay, which
is not a kernel but shares the rate parametrization of ExponentialKernel.
"""

import math

import numpy as np
import torch
from torch import nn


class ExponentialKernel(nn.Module):
    """n-factor kernel K^(n)(t) = sum_j c_j exp(-gamma_j t) with learnable weights and rates.

    Rates gamma_j = exp(logarithmic_rates_j) start on a geometric grid in
    [minimum_rate, maximum_rate] and are projected back onto this interval after
    every optimizer step (project_rates). The weights are positive and normalized
    to ||K^(n)||_{L^2(0,1)} = 1 (see weights), so the overall scale is carried by
    mu and sigma.
    """

    def __init__(self, number_of_factors=4, minimum_rate=0.05, maximum_rate=200.0):
        super().__init__()
        if number_of_factors < 1 or not 0 < minimum_rate <= maximum_rate:
            raise ValueError(
                "ExponentialKernel requires number_of_factors >= 1 "
                "and 0 < minimum_rate <= maximum_rate"
            )
        self.number_of_factors = number_of_factors
        self.minimum_rate, self.maximum_rate = minimum_rate, maximum_rate
        # Registration order (logarithmic_rates, then weight_logits) fixes the parameter order.
        self.logarithmic_rates = nn.Parameter(
            torch.linspace(
                math.log(minimum_rate), math.log(maximum_rate), number_of_factors
            )
        )
        self.weight_logits = nn.Parameter(torch.zeros(number_of_factors))

    @torch.no_grad()
    def project_rates(self):
        """Project the rates back onto [minimum_rate, maximum_rate]; call after every optimizer step."""
        self.logarithmic_rates.clamp_(
            math.log(self.minimum_rate), math.log(self.maximum_rate)
        )

    @property
    def rates(self):
        """gamma_j = exp(logarithmic_rates_j) > 0."""
        return self.logarithmic_rates.exp()

    @property
    def weights(self):
        """Positive weights c with ||K^(n)||_{L^2(0,1)} = 1; the scale is absorbed by mu, sigma."""
        probabilities = self.weight_logits.softmax(dim=0)
        # Two separate calls of self.rates, as in an earlier version of this code: one shared
        # tensor would give the same values but gradients that differ in the last bit.
        pairwise_rate_sums = self.rates[:, None] + self.rates[None, :]
        # G_jk = int_0^1 exp(-(gamma_j + gamma_k) t) dt = -expm1(-s) / s, which tends to 1 as s -> 0.
        gram_matrix = torch.where(
            pairwise_rate_sums > 1e-8,
            -torch.expm1(-pairwise_rate_sums) / pairwise_rate_sums.clamp_min(1e-8),
            1 - pairwise_rate_sums / 2,
        )
        return probabilities / (probabilities @ gram_matrix @ probabilities).sqrt()

    def forward(self, lags):
        """K^(n)(lags) = sum_j c_j exp(-gamma_j lags), for lags of any shape."""
        return (self.weights * torch.exp(-lags[..., None] * self.rates)).sum(-1)


class NeuralKernel(nn.Module):
    """Kernel network of the direct latent SVE: K(t) = g(t/T) / ||g(./T)||_{L^2(0,1)}.

    g is a positive network (two hidden layers, softplus activations and output);
    the norm is computed with Gauss-Legendre quadrature on (0, 1).
    """

    def __init__(self, horizon=1.0, hidden_dimension=16, number_of_quadrature_nodes=64):
        super().__init__()
        if horizon <= 0 or hidden_dimension < 1 or number_of_quadrature_nodes < 1:
            raise ValueError(
                "NeuralKernel requires horizon > 0, hidden_dimension >= 1 "
                "and number_of_quadrature_nodes >= 1"
            )
        self.horizon = horizon
        self.network = nn.Sequential(
            nn.Linear(1, hidden_dimension),
            nn.Softplus(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.Softplus(),
            nn.Linear(hidden_dimension, 1),
            nn.Softplus(),
        )
        nodes, weights = np.polynomial.legendre.leggauss(number_of_quadrature_nodes)
        # Gauss-Legendre on (-1, 1), mapped to (0, 1).
        self.register_buffer(
            "quadrature_nodes", torch.tensor((nodes + 1) / 2, dtype=torch.float32)
        )
        self.register_buffer(
            "quadrature_weights", torch.tensor(weights / 2, dtype=torch.float32)
        )

    def forward(self, lags):
        parameter = self.network[0].weight
        lags = lags.to(parameter)
        nodes = self.quadrature_nodes.to(parameter)
        squared_values = (
            self.network(nodes[:, None] / self.horizon).squeeze(-1).square()
        )
        norm = (self.quadrature_weights.to(parameter) * squared_values).sum().sqrt()
        return self.network(lags[..., None] / self.horizon).squeeze(-1) / norm


class LinearDecay(nn.Module):
    """Learnable linear decay -Gamma X of the latent SDE with linear decay.

    Not a memory kernel: no weights, no sum over factors, no convolution. It is the
    linear part of the latent SDE drift, dX = (-Gamma X + mu(t, X)) dt + Sigma dW,
    integrated exactly by EulerMaruyama. It lives here because it shares the rate
    parametrization of ExponentialKernel (logarithmic rates, geometric initial grid,
    projection onto [minimum_rate, maximum_rate]).

    One rate per state coordinate. Block j of the n d coordinates (j = 0, ..., n - 1,
    one block of d coordinates each) starts at the j-th point of the geometric grid
    of ExponentialKernel, so the initial time scales match those of an n-factor SVE.
    """

    def __init__(self, number_of_factors, dimension, minimum_rate, maximum_rate):
        super().__init__()
        if (
            number_of_factors < 1
            or dimension < 1
            or not 0 < minimum_rate <= maximum_rate
        ):
            raise ValueError(
                "LinearDecay requires number_of_factors >= 1, dimension >= 1 "
                "and 0 < minimum_rate <= maximum_rate"
            )
        self.minimum_rate, self.maximum_rate = minimum_rate, maximum_rate
        self.logarithmic_rates = nn.Parameter(
            torch.linspace(
                math.log(minimum_rate), math.log(maximum_rate), number_of_factors
            ).repeat_interleave(dimension)  # block layout as in expand_noise
        )

    @torch.no_grad()
    def project_rates(self):
        """Project the rates back onto [minimum_rate, maximum_rate]; call after every optimizer step."""
        self.logarithmic_rates.clamp_(
            math.log(self.minimum_rate), math.log(self.maximum_rate)
        )

    @property
    def rates(self):
        """gamma_k = exp(logarithmic_rates_k) > 0, shape (n d,)."""
        return self.logarithmic_rates.exp()
