"""Latent neural stochastic Volterra equations.

- ``data``: reference processes, hybrid Volterra sampler, dataset cache, observation
  noise and real data (realized volatility)
- ``models``: kernels, networks, encoder, decoder, solvers and the latent models
- ``evaluation``: metrics and evaluation of trained runs
- ``config`` / ``train``: experiment configs and the training loop
- ``experiments``: entry point, ``python -m lnsve rough_heston_capacity`` (see experiments.py)
"""

__version__ = "0.2.0"  # the same as in pyproject.toml
