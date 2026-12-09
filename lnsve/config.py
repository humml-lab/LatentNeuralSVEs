"""Experiment configs: defaults (configs/base.yaml), experiment grids
(configs/experiments/*.yaml) and derived settings."""

import re
from copy import deepcopy
from itertools import product
from pathlib import Path

import yaml

DIRECTORY = Path("configs")  # relative to the repository root, where everything is run


def set_nested(config, dotted_key, value):
    """config["model"]["number_of_factors"] = value for dotted_key "model.number_of_factors"."""
    *parents, key = dotted_key.split(".")
    node = config
    for parent in parents:
        node = node.setdefault(parent, {})
    node[key] = deepcopy(value)


MODEL_TYPES = ("latent_neural_sve", "latent_neural_sde", "latent_neural_direct_sve")


def resolve_config(config):
    """Copy of `config` with every derived setting made explicit and checked.

    minimum_rate "auto" = 1 / (horizon_multiplier * T): the slowest factor may
    remember the whole evaluation window [0, horizon_multiplier * T].
    maximum_rate "auto" = 1 / h with h = T / ((N - 1) * substeps): the fastest
    factor forgets within one solver step.
    """
    config = deepcopy(config)
    model, data = config["model"], config["data"]
    if model["type"] not in MODEL_TYPES:
        raise ValueError(f"model.type must be one of {MODEL_TYPES}")
    substeps = config["solver"]["substeps"]
    if (
        not isinstance(substeps, int)
        or substeps < 1
        or data["number_of_observations"] < 2
    ):
        raise ValueError(
            "solver.substeps must be a positive integer and data.number_of_observations >= 2"
        )
    step_size = data["horizon"] / ((data["number_of_observations"] - 1) * substeps)
    # Rates for the SVE's factor kernel and for the SDE's linear decay (ladder S2).
    needs_rates = model["type"] == "latent_neural_sve" or (
        model["type"] == "latent_neural_sde" and model.get("linear_decay", False)
    )
    if needs_rates:
        if model["minimum_rate"] == "auto":
            model["minimum_rate"] = 1 / (
                data["horizon"] * config["evaluation"]["horizon_multiplier"]
            )
        if model["maximum_rate"] == "auto":
            model["maximum_rate"] = 1.0 / step_size
    else:
        model["minimum_rate"] = model["maximum_rate"] = None  # no rates
    return config


def load_base_config():
    """The defaults of every run (base.yaml)."""
    return yaml.safe_load((DIRECTORY / "base.yaml").read_text())


def file_name_token(value):
    """A value as a file-name-safe string, e.g. for run names."""
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(value))


def load_experiment(experiment):
    """Path and contents of an experiment file: "rough_heston_capacity" reads experiments/rough_heston_capacity.yaml."""
    path = Path(experiment)
    if not path.suffix:
        path = DIRECTORY / "experiments" / f"{experiment}.yaml"
    return path, yaml.safe_load(path.read_text())


def variant_overrides(experiment):
    """The overrides of each variant, e.g. [{"data.horizon": 1.0, ...}, {...}].

    [{}] for an experiment without variants.
    """
    _, specification = load_experiment(experiment)
    return [
        dict(variant.get("overrides", {}))
        for variant in specification.get("variants", [{}])
    ]


def experiment_configs(experiment):
    """Resolved run configs of an experiment: "rough_heston_capacity" reads experiments/rough_heston_capacity.yaml.

    base.yaml <- experiment overrides <- variant overrides <- grid values of the
    run; the grid key `process` selects a named process from the `processes`
    section of the experiment file. Every combination of grid values is one run,
    named after the experiment, variant and grid values.
    """
    path, specification = load_experiment(experiment)
    processes = specification.get("processes", {})
    configs = []
    for variant_index, variant in enumerate(specification.get("variants", [{}])):
        common = load_base_config()
        overrides = {
            **specification.get("overrides", {}),
            **variant.get("overrides", {}),
        }
        for dotted_key, value in overrides.items():
            set_nested(common, dotted_key, value)
        grid = {**specification.get("grid", {}), **variant.get("grid", {})}
        for values in product(*grid.values()):
            config = deepcopy(common)
            swept = dict(zip(grid, values))
            for dotted_key, value in swept.items():
                settings = (
                    processes[value] if dotted_key == "process" else {dotted_key: value}
                )
                for key, setting in settings.items():
                    set_nested(config, key, setting)
            name = "_".join(
                [path.stem, f"v{variant_index}"]
                + [f"{key}-{file_name_token(value)}" for key, value in swept.items()]
            )
            if len(name) > 240:
                raise ValueError(f"run name too long for the file system: {name}")
            config["run"] = {
                "name": name,
                "experiment": path.stem,
                "variant": variant_index,
                "swept": swept,
            }
            configs.append(resolve_config(config))
    return configs
