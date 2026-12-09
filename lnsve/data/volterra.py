"""Hybrid Volterra sampler (kappa = 1) for the reference processes.

Paths of X_t = X_0 + int_0^t K(t - s) dY_s,  dY = b(X) dt + sigma(X) dW
are simulated in float64 on a grid `substeps` times finer than the observations.
"""

import itertools
import math
from functools import lru_cache

import numpy as np
import torch
from scipy.integrate import quad


@lru_cache(maxsize=64)
def cell_integrals(kernel, step_size, number_of_steps, kernel_exponent=None):
    """Cell averages c_m = (1/h) int_{mh}^{(m+1)h} K for m < number_of_steps, and int_0^h K^2.

    kernel_exponent alpha: K(u) = u^(alpha - 1) / Gamma(alpha) in closed form,
        int_a^b K = (b^alpha - a^alpha) / Gamma(alpha + 1),
        int_0^h K^2 = h^(2 alpha - 1) / ((2 alpha - 1) Gamma(alpha)^2).
    None: any kernel, by quadrature.

    The sum-of-exponentials kernel K(u) = sum_j c_j exp(-gamma_j u) of the
    multi-timescale OU process also has a closed form,
        int_a^b K = sum_j c_j exp(-gamma_j a) (1 - exp(-gamma_j (b - a))) / gamma_j,
        int_0^h K^2 = sum_{j,k} c_j c_k (1 - exp(-(gamma_j + gamma_k) h)) / (gamma_j + gamma_k),
    but it is integrated by quadrature on purpose: the closed form differs from
    the quadrature by up to 7e-14 (relative).
    """
    cell_edges = np.arange(number_of_steps + 1) * step_size
    if kernel_exponent is not None:
        integrals_over_cells = np.diff(cell_edges**kernel_exponent) / math.gamma(
            kernel_exponent + 1
        )
        squared_kernel_integral = step_size ** (2 * kernel_exponent - 1) / (
            (2 * kernel_exponent - 1) * math.gamma(kernel_exponent) ** 2
        )
    else:
        integrals_over_cells = np.array(
            [
                quad(kernel, left, right, epsabs=1e-12)[0]
                for left, right in itertools.pairwise(cell_edges)
            ]
        )
        squared_kernel_integral = quad(
            lambda lag: kernel(lag) ** 2, 0, step_size, epsabs=1e-12
        )[0]
    return integrals_over_cells / step_size, squared_kernel_integral


@torch.no_grad()
def hybrid_sample(process, times, batch_size, *, substeps=4, generator=None):
    """Paths at `times` (time, batch, dimension), float64.

    Older cells use the cell-averaged kernel c_m. In the newest cell the
    integral Z = int K(t_{k+1} - s) dW_s is sampled exactly, jointly with dW:
    Z = c_0 dW + sqrt(int_0^h K^2 - h c_0^2) * xi with an independent xi.
    """
    time_values = np.asarray(times.detach().cpu(), dtype=np.float64)
    if (
        time_values.ndim != 1
        or len(time_values) < 2
        or not np.isfinite(time_values).all()
    ):
        raise ValueError("hybrid_sample requires a finite vector of at least two times")
    if time_values[0] != 0 or not np.allclose(
        np.diff(time_values), time_values[1] - time_values[0]
    ):
        raise ValueError("hybrid_sample requires a regular grid starting at zero")
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError("hybrid_sample requires a positive integer number of substeps")
    number_of_steps = (len(time_values) - 1) * substeps
    step_size = (time_values[1] - time_values[0]) / substeps
    cell_averages, squared_kernel_integral = cell_integrals(
        process.kernel, step_size, number_of_steps, process.kernel_exponent
    )
    kernel_weights = torch.as_tensor(
        cell_averages, dtype=torch.float64, device=times.device
    )

    # One draw for both noises (dW and xi); two separate draws give other numbers.
    standard_normals = torch.randn(
        2,
        number_of_steps,
        batch_size,
        process.dimension,
        dtype=torch.float64,
        device=times.device,
        generator=generator,
    )
    brownian_increments = standard_normals[0] * math.sqrt(step_size)
    newest_cell_integrals = (
        kernel_weights[0] * brownian_increments
        + math.sqrt(max(0, squared_kernel_integral - step_size * cell_averages[0] ** 2))
        * standard_normals[1]
    )

    # Increments dY_j = b(X_j) h + sigma(X_j) dW_j, weighted by the kernel.
    volterra_increments = torch.empty_like(brownian_increments)
    state = torch.full(
        (batch_size, process.dimension),
        process.initial_value,
        dtype=torch.float64,
        device=times.device,
    )
    paths = [state]
    for step in range(number_of_steps):
        drift, diffusion = process.coefficients(state)
        volterra_increments[step] = (
            drift * step_size + diffusion * brownian_increments[step]
        )
        # X_{k+1} = X_0 + sum_j c_{k-j} dY_j  (newest cell first after the flip)
        state = process.initial_value + torch.einsum(
            "j,jbd->bd",
            kernel_weights[: step + 1].flip(0),
            volterra_increments[: step + 1],
        )
        # Newest cell: replace the averaged c_0 dW_k by the exact integral Z_k.
        state = state + diffusion * (
            newest_cell_integrals[step] - kernel_weights[0] * brownian_increments[step]
        )
        if (step + 1) % substeps == 0:
            paths.append(state)
    return torch.stack(paths)
