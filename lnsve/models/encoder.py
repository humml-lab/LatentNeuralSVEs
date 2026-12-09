"""Encoder e_t: backward GRU over the observations, interpolated onto the solver grid."""

import torch
from torch import nn


class BackwardRecurrentEncoder(nn.Module):
    """Encoding e_{tau_i} of the observations x_{tau_i}, ..., x_{tau_N} (backward in time).

    A single-layer GRU reads the observations from the last to the first; a
    linear output layer maps its hidden state to the encoding.
    """

    def __init__(
        self, observation_dimension, hidden_dimension=16, context_dimension=16
    ):
        super().__init__()
        if min(observation_dimension, hidden_dimension, context_dimension) < 1:
            raise ValueError("BackwardRecurrentEncoder requires positive dimensions")
        # Creation order (recurrent network, then output layer) fixes the random initialization.
        self.recurrent_network = nn.GRU(observation_dimension, hidden_dimension)
        self.output_layer = nn.Linear(hidden_dimension, context_dimension)

    def forward(self, observations):
        """observations (time, batch, observation_dimension) -> encoding (time, batch, context_dimension)."""
        hidden_states, _ = self.recurrent_network(observations.flip(0))
        return self.output_layer(hidden_states).flip(0)


def interpolate_encoding(encoding, substeps):
    """Encoding at the left end of every solver step, linear between observation times.

    encoding (N, batch, context_dimension) at the observation times
    -> ((N - 1) * substeps, batch, context_dimension) at the solver times
    t_k = tau_i + (j / substeps)(tau_{i+1} - tau_i), j = 0, ..., substeps - 1.
    """
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError(
            "interpolate_encoding requires a positive integer number of substeps"
        )
    fractions = (
        torch.arange(substeps, device=encoding.device, dtype=encoding.dtype) / substeps
    )
    return torch.lerp(
        encoding[:-1, None], encoding[1:, None], fractions[None, :, None, None]
    ).flatten(0, 1)
