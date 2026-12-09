# Latent Neural Stochastic Volterra Equations via Markovian Memory Factors

Code for the workshop paper by Marc Pritsch and Georgia Koppe,
*NeurIPS 2026 Workshop: AI for Stochastic Dynamics*. [Paper](https://openreview.net/forum?id=CxPMsxzlxy)

This branch (`neurips-2026-stody`) holds the code of the paper. The tables and figures in
`figures/` were recomputed from a new run of the sweep with this code; see
[Differences from the paper](#differences-from-the-paper). The `main` branch contains the
further developed code base.

## Installation

Python 3.12:

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
```

The CDE encoder (`model.encoder: cde`, not used in the paper) additionally needs
`venv/bin/pip install torchcde==0.2.5`.

## Reproducing the paper

**1. Train the sweep:** 240 runs, i.e. 4 reference processes (fractional OU with
H = 0.1 and 0.25, multi-timescale OU, rough Heston variance) × capacities 2, 4, 16 ×
latent SDE and latent SVE × 10 seeds.

```bash
venv/bin/python main.py --workers 8
```

Each run takes about 11–14 minutes on one CPU thread, so the sweep takes about 6–7
hours with 8 workers (about 51 hours with the default `--workers 1`). The batch name of
the sweep is printed at the start; runs are written to `runs/`. An interrupted sweep is
completed with `--sweep-batch <batch> --skip-existing`; `python main.py --help` lists
the options for running only parts of the grid.

**2. Compute all tables and figures:**

```bash
venv/bin/python figures/make_figures.py --table-sweep <batch> --learning-curve-sweep <batch>
```

| Paper | Output of `figures/make_figures.py` |
| --- | --- |
| Tables 1–3 | printed summary tables per process (mean and std over seeds; `acf_error`, `wasserstein_mean`, `hurst_error`, their `extrap_` versions, and the kernel errors) |
| Figures 1–4 | `figures/<process>_metrics_over_training.pdf` |
| Figures 5–8 | `figures/<process>_trajectories.pdf` (top) and `figures/<process>_acf.pdf` (bottom) |
| Figures 9–12 | `figures/<process>_kernel_shape.pdf` (top) and `figures/<process>_kernel_decoder.pdf` (bottom) |

`--part tables` (about 2 minutes) or `--part learning-curves` (about 10 minutes, it
evaluates the intermediate checkpoints) computes only one of the two parts.

The figures in `figures/` were computed from the sweep `2026-12-03_18-09-55_sweep`, the
default of `make_figures.py`. The trained runs are not part of the repository; after
training your own sweep, pass its batch name for both arguments. Training is seeded, but
results can differ across hardware and library versions, so a new sweep reproduces the
results statistically rather than digit for digit.

## Differences from the paper

The runs behind the paper were trained before the noise of the SDE solver was seeded, so
they cannot be reproduced exactly. The tables and figures in `figures/` were therefore
recomputed from one new sweep with the code of this branch. The qualitative conclusions
of the paper are unchanged. In detail:

- **One sweep.** The paper used two sweeps: one for the tables and Figures 5–12, and an
  earlier one for the learning curves (Figures 1–4), which was trained without the bounds
  on the decay rates γ that this code applies. Here, all tables and figures come from the
  same sweep.
- **ACF lags of the learning curves.** Figures 1–4 now evaluate the ACF error over 160
  lags, as described in Appendix B.5 and as in the tables; the paper's Figures 1–4 used 80.
- **Diverged runs.** The latent SDE with capacity 4 and seed 1 diverges during training
  for fractional OU with H = 0.1 and H = 0.25, so these two cells use 9 seeds. In the
  paper, these two cells and fractional OU with H = 0.1, latent SVE, capacity 16 use 9
  seeds, although the captions state 10.
- **Corrections.** Table 2 prints 0.4008 as 0.400 instead of 0.401. Appendix D should
  read m_φ(e₀) instead of m_φ(e₁).

## Code structure

```
configs/config_sweep.yaml   the whole experiment: processes, capacities, seeds, model, training
main.py                     trains the sweep (one run per grid cell, optionally in parallel)
train.py                    trains one run
models/                     latent neural SDE and SVE, encoders
processes/                  the reference processes (Volterra Euler-Maruyama simulation)
utils.py                    building models and processes from a config
evaluation/                 metrics, loading runs and sampling from them, evaluation of a sweep
figures/                    make_figures.py and the recomputed figures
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
