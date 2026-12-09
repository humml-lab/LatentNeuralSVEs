"""Drift mu, diffusion sigma and control u networks (optional clamp at B)."""

import torch
from torch import nn
from torch.nn import functional


def multilayer_perceptron(input_dimension, hidden_dimension, output_dimension):
    """One hidden layer with softplus activation."""
    return nn.Sequential(
        nn.Linear(input_dimension, hidden_dimension),
        nn.Softplus(),
        nn.Linear(hidden_dimension, output_dimension),
    )


class NeuralCoefficients(nn.Module):
    """Drift mu(t, z), diffusion sigma(t, z) > 0 (diagonal) and control u(t, z, e).

    All three networks have one hidden layer of the same width, so they can be
    evaluated together in one batched matrix product (see `prepare`).

    noise_dimension: dimension of the driving Brownian motion and of the control u.
    Default latent_dimension (independent noise per coordinate). A divisor of
    latent_dimension gives shared noise: state coordinate k is driven by noise
    coordinate k mod noise_dimension, with its own coefficient sigma_k (shared-noise SDE).
    """

    def __init__(
        self,
        latent_dimension,
        context_dimension,
        hidden_dimension=16,
        control_bound=None,
        diffusion_bound=None,
        noise_dimension=None,
        control_state_dimension=None,
    ):
        super().__init__()
        if min(latent_dimension, context_dimension, hidden_dimension) < 1:
            raise ValueError("NeuralCoefficients requires positive dimensions")
        if (control_bound is not None and control_bound <= 0) or (
            diffusion_bound is not None and diffusion_bound <= 0
        ):
            raise ValueError("NeuralCoefficients requires positive bounds or None")
        noise_dimension = (
            latent_dimension if noise_dimension is None else noise_dimension
        )
        if noise_dimension < 1 or latent_dimension % noise_dimension:
            raise ValueError(
                "noise_dimension must be a positive divisor of latent_dimension"
            )
        # Given control_state_dimension: Markovian control on its own input state,
        # even if that has the latent dimension (n = 1).
        self.separate_control_input = control_state_dimension is not None
        control_state_dimension = (
            latent_dimension
            if control_state_dimension is None
            else control_state_dimension
        )
        if control_state_dimension < 1:
            raise ValueError("control_state_dimension must be positive")
        self.latent_dimension = latent_dimension
        self.context_dimension = context_dimension
        self.hidden_dimension = hidden_dimension
        self.noise_dimension = noise_dimension
        self.control_state_dimension = control_state_dimension
        self.control_bound = control_bound
        self.diffusion_bound = diffusion_bound
        # Creation order drift -> diffusion -> control fixes the random initialization.
        self.drift_network = multilayer_perceptron(
            1 + latent_dimension, hidden_dimension, latent_dimension
        )
        self.diffusion_network = multilayer_perceptron(
            1 + latent_dimension, hidden_dimension, latent_dimension
        )
        self.control_network = multilayer_perceptron(
            1 + control_state_dimension + context_dimension,
            hidden_dimension,
            noise_dimension,
        )
        self.reset_maxima()

    @property
    def shared_noise(self):
        """True if fewer noise than state coordinates (shared-noise SDE)."""
        return self.noise_dimension != self.latent_dimension

    def expand_noise(self, values):
        """Noise-space values (batch, noise_dimension) -> state space (batch, latent_dimension).

        Identity without shared noise; otherwise state coordinate k gets noise
        coordinate k mod noise_dimension (applied to Brownian increments and to u).
        """
        if not self.shared_noise:
            return values
        return values.repeat(1, self.latent_dimension // self.noise_dimension)

    def reset_maxima(self):
        """Forget the recorded maxima of sigma and |u| (taken before clamping)."""
        self.maximum_diffusion = None
        self.maximum_control = None

    @staticmethod
    def _running_maximum(current_maximum, values):
        maximum = values.detach().abs().max()
        return (
            maximum
            if current_maximum is None
            else torch.maximum(current_maximum, maximum)
        )

    def prepare_coefficient(self, times, context=None):
        """Precompute everything that does not depend on the state; return evaluate(step, latent, control_state=None).

        times: solver grid (steps,); context: interpolated encoding (steps, batch,
        context_dimension) for the posterior, None for the prior (u = 0).
        evaluate returns the posterior drift mu + sigma u, the diffusion sigma and
        the KL rate |u|^2 / 2 at solver step `step`; control_state is the input
        state of a Markovian control (separate_control_input), ignored otherwise.
        """
        networks = [self.drift_network, self.diffusion_network]
        if context is not None:
            networks.append(self.control_network)
        latent_dimension, hidden_dimension = (
            self.latent_dimension,
            self.hidden_dimension,
        )
        shared_noise = self.shared_noise
        # A control with its own input state cannot share the fused first layer.
        separate_control = self.separate_control_input and context is not None
        fused_networks = networks[:2] if separate_control else networks
        # First layers: input (t, z, e) splits into W_t t + W_z z + W_e e + b.
        state_weights = torch.cat(
            [
                network[0].weight[:, 1 : 1 + latent_dimension]
                for network in fused_networks
            ]
        )
        time_weights = torch.cat(
            [network[0].weight[:, 0] for network in fused_networks]
        )
        first_layer_bias = torch.cat([network[0].bias for network in fused_networks])
        first_layer_offsets = (times[:, None] * time_weights + first_layer_bias)[
            :, None, :
        ]
        if context is not None and not separate_control:
            projected_context = functional.linear(
                context, self.control_network[0].weight[:, 1 + latent_dimension :]
            )
            # Only the control rows see the context: pad the drift and diffusion rows with zeros.
            first_layer_offsets = first_layer_offsets + functional.pad(
                projected_context, (2 * hidden_dimension, 0)
            )
        if separate_control:
            control_layer = self.control_network[0]
            control_state_dimension = self.control_state_dimension
            control_state_weights = control_layer.weight[
                :, 1 : 1 + control_state_dimension
            ]
            control_offsets = (
                (times[:, None] * control_layer.weight[:, 0] + control_layer.bias)[
                    :, None, :
                ]
                + functional.linear(
                    context, control_layer.weight[:, 1 + control_state_dimension :]
                )
            ).unbind()
        # The fused output layer needs equal output sizes. With shared noise the
        # control maps to noise_dimension and gets its own output layer.
        output_networks = (
            networks[:2] if (shared_noise or separate_control) else networks
        )
        output_weights = torch.stack(
            [network[2].weight.T for network in output_networks]
        )
        output_bias = torch.stack([network[2].bias for network in output_networks])[
            :, None, :
        ]
        first_layer_offsets = first_layer_offsets.unbind()

        def evaluate(step, latent, control_state=None):
            hidden_activations = functional.softplus(
                functional.linear(latent, state_weights) + first_layer_offsets[step]
            )
            hidden_activations = hidden_activations.reshape(
                -1, len(fused_networks), hidden_dimension
            ).transpose(0, 1)
            outputs = (
                torch.bmm(hidden_activations[: len(output_networks)], output_weights)
                + output_bias
            )
            drift, diffusion = outputs[0], functional.softplus(outputs[1])
            self.maximum_diffusion = self._running_maximum(
                self.maximum_diffusion, diffusion
            )
            if self.diffusion_bound is not None:
                diffusion = diffusion.clamp(max=self.diffusion_bound)
            if context is None:
                return drift, diffusion, latent.new_zeros(latent.shape[0])
            if separate_control:
                if control_state is None:
                    raise ValueError("a Markovian control needs control_state")
                control_hidden = functional.softplus(
                    functional.linear(control_state, control_state_weights)
                    + control_offsets[step]
                )
                control = functional.linear(
                    control_hidden,
                    self.control_network[2].weight,
                    self.control_network[2].bias,
                )
            elif shared_noise:
                control = functional.linear(
                    hidden_activations[2],
                    self.control_network[2].weight,
                    self.control_network[2].bias,
                )
            else:
                control = outputs[2]
            self.maximum_control = self._running_maximum(self.maximum_control, control)
            if self.control_bound is not None:
                control = control.clamp(-self.control_bound, self.control_bound)
            return (
                drift + diffusion * self.expand_noise(control),
                diffusion,
                0.5 * control.square().sum(-1),
            )

        return evaluate
