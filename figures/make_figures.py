"""Tables from the reports (reports/<experiment>.csv, written by python -m lnsve).

    venv/bin/python figures/make_figures.py

Rough Heston table: Hurst and ACF error on the training window, mean ± std over seeds,
for the latent SDE and latent SVE (rough_heston_capacity) and the latent SVE with
full-state control (markovian_control_capacity), at n = 2, 4, 16. Printed and written to
figures/out/rough_heston_table.tex. A * marks cells with fewer than 10 finished seeds
(diverged runs are left out of the averages).
"""

# %% Settings
from pathlib import Path

import pandas as pd

REPORTS, OUT = Path("reports"), Path("figures/out")
ROWS = [  # label, report, rows of the report
    ("Latent SDE", "rough_heston_capacity", {"model.type": "latent_neural_sde"}),
    ("Latent SVE", "rough_heston_capacity", {"model.type": "latent_neural_sve"}),
    ("Latent SVE with full-state control", "markovian_control_capacity", {}),
]
METRICS = [("train_hurst_error", "Hurst error"), ("train_acf_error", "ACF error")]
CAPACITIES = [2, 4, 16]


def read_report(experiment):
    # round_trip: the floats exactly as written
    return pd.read_csv(REPORTS / f"{experiment}.csv", float_precision="round_trip")


def cell(values):
    marker = "*" if len(values) < 10 else ""
    return f"{values.mean():.3f} ± {values.std():.3f}{marker}"


# %% Rough Heston table
lines = []
for label, experiment, selection in ROWS:
    report = read_report(experiment)
    report = report[report.status == "done"]
    for column, value in selection.items():
        report = report[report[column] == value]
    cells = [
        cell(report.loc[report["model.number_of_factors"] == n, metric])
        for metric, _ in METRICS
        for n in CAPACITIES
    ]
    lines.append((label, cells))

header = [f"{name}, n={n}" for _, name in METRICS for n in CAPACITIES]
table = pd.DataFrame(
    [cells for _, cells in lines], index=[label for label, _ in lines], columns=header
)
print(table.to_string())

OUT.mkdir(parents=True, exist_ok=True)
latex = "\n".join(
    f"{label} & " + " & ".join(c.replace("±", r"$\pm$") for c in cells) + r" \\"
    for label, cells in lines
)
(OUT / "rough_heston_table.tex").write_text(latex + "\n")
print(f"\nwritten: {OUT / 'rough_heston_table.tex'}")
