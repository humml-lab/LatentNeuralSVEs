# Latent Neural Stochastic Volterra Equations

> **Workshop paper:** the code for "Latent Neural Stochastic Volterra Equations via
> Markovian Memory Factors" (Marc Pritsch, Georgia Koppe; NeurIPS 2026 Workshop: AI for
> Stochastic Dynamics) is on the branch
> [`neurips-2026-stody`](https://github.com/humml-lab/LatentNeuralSVEs/tree/neurips-2026-stody).
> [Paper](https://openreview.net/forum?id=CxPMsxzlxy)

This branch holds the current code base (package `lnsve`): latent neural stochastic
Volterra equations (SVEs), whose memory kernel is a mixture of Ornstein–Uhlenbeck
factors so that the augmented state is Markovian, and latent neural SDEs for
comparison. Both are trained by variational inference from noisy observations, without
access to the driving noise or the kernel.

## Installation

Python 3.12:

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
```

Everything is run from the repository root.

## Running an experiment

Each file in `configs/experiments/` is one experiment: a grid of runs on top of the
defaults in `configs/base.yaml`.

```bash
venv/bin/python -m lnsve rough_heston_capacity --dry-run      # how many runs, how many pending
venv/bin/python -m lnsve rough_heston_capacity --workers 8    # train the pending runs, write reports/
```

Every run writes `runs/<name>/`: the resolved config with the git commit, the git diff and
the installed packages, `training.csv` (loss terms, gradient norm and diagnostics per
step), `evaluation.csv` (held-out ELBO and metrics every 100 steps), checkpoints, the
final model and `done.txt` (or `diverged.txt` if the loss or gradient became
non-finite). Restarting is always safe: finished and diverged runs are skipped,
interrupted runs start again. Afterwards `reports/<experiment>.csv` holds one row per
run (status, grid values, metrics on the training window [0, T] and the extrapolation
window [T, 2T]) and `reports/<experiment>_learning_curves.csv` the stacked
`evaluation.csv` files.

## Experiments

| Experiment | What |
| --- | --- |
| `rough_heston_capacity` | latent SDE and latent SVE on rough Heston variance, n = 2, 4, 16, 10 seeds |
| `markovian_control_capacity` | latent SVE with full-state posterior control u(t, V, e), n = 2, 4, 16, 10 seeds |
| `realized_volatility` | S&P 500 daily realized volatility, learned observation noise |
| `realized_volatility_fixed_noise` | the same with fixed observation noise levels |

The rough Heston table (Hurst and ACF error, mean ± std over seeds) is computed from the
reports of the first two experiments:

```bash
venv/bin/python -m lnsve rough_heston_capacity markovian_control_capacity --workers 8
venv/bin/python figures/make_figures.py
```

Scripts for the remaining figures will follow.

## Data

The S&P 500 experiments need `data/sp500_realized_volatility.csv`. It is derived from
copies of the Oxford-Man Realized Library (discontinued in 2022) in the CRAN package
dccmidas 0.1.3:

```bash
venv/bin/python scripts/prepare_market_data.py
```

## Code structure

```
configs/                base.yaml (defaults) and experiments/ (one file per experiment)
lnsve/
  config.py             experiment files -> resolved run configs
  data/                 reference processes, hybrid Volterra sampler, dataset cache, real data
  models/               kernels, networks, encoder, decoder, solvers, latent models
  train.py              one run
  evaluation/           metrics and the evaluation of runs and experiments
  experiments.py        entry point: pending runs -> training -> reports
scripts/                data preparation
figures/                make_figures.py (reads reports/)
```

## Citation

```bibtex
@inproceedings{pritsch2026latent,
  title     = {Latent Neural Stochastic Volterra Equations via Markovian Memory Factors},
  author    = {Pritsch, Marc and Koppe, Georgia},
  booktitle = {NeurIPS 2026 Workshop: AI for Stochastic Dynamics},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
