"""Exponential factor Euler, Euler-Maruyama and Volterra-Euler steps."""

from typing import NamedTuple

import torch

from .encoder import interpolate_encoding


def validate_times(times):
    if times.ndim != 1 or len(times) < 2:
        raise ValueError("times must be a vector with at least two entries")
    if not torch.isfinite(times).all() or not (times[1:] > times[:-1]).all():
        raise ValueError("times must be finite and strictly increasing")


def solver_grid(times, substeps):
    """Left ends t_k and sizes h_k of the solver steps, `substeps` equal steps per observation interval.

    times (N,) -> solver_times ((N - 1) * substeps,), step_sizes ((N - 1) * substeps,)
    """
    validate_times(times)
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    intervals = torch.diff(times)
    fractions = (
        torch.arange(substeps, device=times.device, dtype=times.dtype) / substeps
    )
    solver_times = (times[:-1, None] + intervals[:, None] * fractions).flatten()
    step_sizes = (intervals / substeps).repeat_interleave(substeps)
    return solver_times, step_sizes


def brownian_increments(step_sizes, batch_size, dimension, generator=None):
    """All Brownian increments Delta W_k ~ N(0, h_k I) at once: (steps, batch, dimension)."""
    standard_normals = torch.randn(
        (len(step_sizes), batch_size, dimension),
        device=step_sizes.device,
        dtype=step_sizes.dtype,
        generator=generator,
    )
    return standard_normals * step_sizes[:, None, None].sqrt()


class ExponentialFactorEuler:
    """Exponential Euler scheme for the n-factor approximation, Eq. (ExpEuler).

    State V = (V^1, ..., V^n), shape (batch, n, d), with V_0 = 0; latent
    Z = Z_0 + sum_j V^j; update V^j <- exp(-gamma_j h) (V^j + c_j dY) with
    dY = b h + sigma dW, b the (posterior) drift and sigma the diffusion at Z.
    """

    def __init__(self, kernel, initial_value):
        self.kernel = kernel  # ExponentialKernel: weights c_j and rates gamma_j
        self.initial_value = initial_value  # Z_0, shape (d,)

    def initial_state(self, batch_size):
        return self.initial_value.new_zeros(
            batch_size, self.kernel.number_of_factors, len(self.initial_value)
        )

    def latent(self, state):
        """Z = Z_0 + sum_j V^j, shape (batch, d)."""
        return self.initial_value + state.sum(dim=-2)

    def control_state(self, state):
        """Factor state V = (V^1, ..., V^n) flattened to (batch, n d) for a Markovian control."""
        return state.flatten(start_dim=1)

    def prepare(self, step_sizes):
        """Precompute weights and decays exp(-gamma_j h_k); return advance(step, state, drift, diffusion, increment)."""
        # Order as in an earlier version of this code (weights, then rates): the autograd graph,
        # and with it the rounding of the rate gradients, depends on it.
        weights = self.kernel.weights[None, :, None]
        decays = torch.exp(-step_sizes[:, None] * self.kernel.rates)[..., None].unbind()
        step_sizes = step_sizes.unbind()

        def advance(step, state, drift, diffusion, increment):
            volterra_increment = drift * step_sizes[step] + diffusion * increment
            return decays[step] * (state + weights * volterra_increment[:, None, :])

        return advance


class EulerMaruyama:
    """Euler-Maruyama scheme of the latent SDE baseline: Z <- Z + b h + sigma dW.

    The state is the latent Z itself, shape (batch, dimension); dimension n * d
    for the baseline with matched state dimension. With a linear decay
    (LinearDecay, ladder S2), the decay is integrated exactly as in the
    exponential factor scheme: Z <- exp(-Gamma h) (Z + b h + sigma dW).
    """

    def __init__(self, initial_value, decay=None):
        self.initial_value = initial_value  # Z_0, shape (dimension,)
        self.decay = decay  # LinearDecay, if applicable

    def initial_state(self, batch_size):
        return self.initial_value.expand(batch_size, -1)

    def latent(self, state):
        return state

    def control_state(self, state):
        """The SDE's state is already its full Markov state."""
        return state

    def prepare(self, step_sizes):
        """Return advance(step, state, drift, diffusion, increment)."""
        if self.decay is not None:
            # exp(-gamma_k h_l) for every step l and coordinate k: (steps, n d)
            decays = torch.exp(-step_sizes[:, None] * self.decay.rates).unbind()
        step_sizes = step_sizes.unbind()

        def advance(step, state, drift, diffusion, increment):
            if self.decay is None:
                # unchanged line, so the baseline stays bit-identical
                return state + drift * step_sizes[step] + diffusion * increment
            return decays[step] * (
                state + drift * step_sizes[step] + diffusion * increment
            )

        return advance


class Simulation(NamedTuple):
    latent_path: torch.Tensor  # Z at the observation times, (N, batch, d)
    final_state: torch.Tensor  # solver state at the last time, to continue the path
    kullback_leibler_divergence: torch.Tensor  # (h/2) sum_k |u_k|^2 per path, (batch,)


def simulate_markovian_euler(
    scheme,
    coefficients,
    times,
    batch_size,
    *,
    encoding=None,
    substeps=1,
    initial_state=None,
    generator=None,
    increments=None,
):
    """Simulate a Markovian scheme on the solver grid and observe Z at `times`.

    encoding: e at the observation times (N, batch, context_dimension) for the
    posterior, None for the prior. increments: given Brownian increments
    (steps, batch, noise_dimension), e.g. to couple grids; drawn if None. With
    shared noise (noise_dimension < state dimension) each increment is expanded
    to the state before the update (coefficients.expand_noise).
    """
    times = times.to(scheme.initial_value)  # the model's dtype and device
    if encoding is not None and encoding.shape[:2] != (len(times), batch_size):
        raise ValueError("encoding must have shape (time, batch, context_dimension)")
    solver_times, step_sizes = solver_grid(times, substeps)
    dimension = coefficients.noise_dimension
    if increments is None:
        increments = brownian_increments(step_sizes, batch_size, dimension, generator)
    elif increments.shape != (len(step_sizes), batch_size, dimension):
        raise ValueError("increments must have shape (steps, batch, noise_dimension)")
    state = scheme.initial_state(batch_size) if initial_state is None else initial_state
    path = [scheme.latent(state)]
    kullback_leibler_divergence = state.new_zeros(batch_size)
    context = None if encoding is None else interpolate_encoding(encoding, substeps)
    evaluate = coefficients.prepare_coefficient(solver_times, context)
    advance = scheme.prepare(step_sizes)
    step_sizes = step_sizes.unbind()
    for step, increment in enumerate(increments.unbind()):
        drift, diffusion, kullback_leibler_rate = evaluate(
            step, scheme.latent(state), scheme.control_state(state)
        )
        state = advance(
            step, state, drift, diffusion, coefficients.expand_noise(increment)
        )
        kullback_leibler_divergence = (
            kullback_leibler_divergence + step_sizes[step] * kullback_leibler_rate
        )
        if (step + 1) % substeps == 0:  # an observation time
            path.append(scheme.latent(state))
    return Simulation(torch.stack(path), state, kullback_leibler_divergence)


class VolterraHistory(NamedTuple):
    times: torch.Tensor  # left ends t_l of all past solver steps
    increments: torch.Tensor  # their increments dY_l, (steps, batch, d)
    value: torch.Tensor  # Z at the last time, (batch, d)


def simulate_volterra_euler(
    kernel,
    coefficients,
    initial_value,
    times,
    batch_size,
    *,
    encoding=None,
    substeps=1,
    initial_state=None,
    generator=None,
    increments=None,
):
    """Volterra-Euler scheme, Eq. (VolterraEuler): Z_k = Z_0 + sum_{l<k} K(t_k - t_l) dY_l.

    Keeps the full history of increments: cost O(M^2); memory O(M) without
    gradients, O(M^2) with autograd (every step stacks the history). A
    VolterraHistory as initial_state continues a previous simulation (forecasting).
    """
    times = times.to(initial_value)
    if encoding is not None and encoding.shape[:2] != (len(times), batch_size):
        raise ValueError("encoding must have shape (time, batch, context_dimension)")
    solver_times, step_sizes = solver_grid(times, substeps)
    dimension = len(initial_value)
    if increments is None:
        increments = brownian_increments(step_sizes, batch_size, dimension, generator)
    elif increments.shape != (len(step_sizes), batch_size, dimension):
        raise ValueError("increments must have shape (steps, batch, dimension)")
    history = [] if initial_state is None else list(initial_state.increments.unbind())
    past_times = solver_times[:0] if initial_state is None else initial_state.times
    source_times = torch.cat((past_times, solver_times))
    # On a regular grid every lag is a multiple of h: one kernel vector suffices.
    # (float32 grids on long horizons jitter by ~1e-4 relative, hence rtol=1e-3.)
    regular = torch.allclose(
        step_sizes, step_sizes[:1].expand_as(step_sizes), rtol=1e-3, atol=0
    ) and (
        len(past_times) == 0
        or torch.allclose(
            torch.diff(torch.cat((past_times, solver_times[:1]))),
            step_sizes[:1].expand(len(past_times)),
            rtol=1e-3,
            atol=0,
        )
    )
    if regular:
        kernel_values = kernel(
            torch.arange(
                1, len(source_times) + 1, device=times.device, dtype=times.dtype
            )
            * step_sizes[0]
        )
        kernel_matrix = None
    else:
        end_times = torch.cat((solver_times[1:], times[-1:]))
        kernel_matrix = kernel(
            (end_times[:, None] - source_times[None, :]).clamp_min(0)
        )
    state = (
        initial_value.expand(batch_size, -1)
        if initial_state is None
        else initial_state.value
    )
    path = [state]
    kullback_leibler_divergence = times.new_zeros(batch_size)
    context = None if encoding is None else interpolate_encoding(encoding, substeps)
    evaluate = coefficients.prepare_coefficient(solver_times, context)
    for step in range(len(step_sizes)):
        drift, diffusion, kullback_leibler_rate = evaluate(step, state)
        history.append(drift * step_sizes[step] + diffusion * increments[step])
        weights = (
            kernel_values[: len(history)].flip(0)
            if kernel_matrix is None
            else kernel_matrix[step, : len(history)]
        )
        state = initial_value + torch.einsum("j,jbd->bd", weights, torch.stack(history))
        kullback_leibler_divergence = (
            kullback_leibler_divergence + step_sizes[step] * kullback_leibler_rate
        )
        if (step + 1) % substeps == 0:
            path.append(state)
    return Simulation(
        torch.stack(path),
        VolterraHistory(source_times, torch.stack(history), state),
        kullback_leibler_divergence,
    )
