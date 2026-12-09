from models import (
    CDEEncoder,
    GRUEncoder,
    LatentNeuralSDE,
    LatentNeuralSVE,
    LinearEncoder,
)
from processes import (
    FractionalOrnsteinUhlenbeckProcess,
    RoughHeston,
    SumOfExponentialsOrnsteinUhlenbeckProcess,
)

ENCODER_MAP = {
    "linear": LinearEncoder,
    "gru": GRUEncoder,
    "cde": CDEEncoder,
}

MODEL_MAP = {
    "sde": LatentNeuralSDE,
    "sve": LatentNeuralSVE,
}

PROCESS_MAP = {
    "rough_heston": RoughHeston,
    "fractional_ou": FractionalOrnsteinUhlenbeckProcess,
    "sum_of_exponentials_ou": SumOfExponentialsOrnsteinUhlenbeckProcess,
}


class LinearScheduler:
    """Linearly ramps a weight from 0 to `maxval` over `iters` steps, then holds."""

    def __init__(self, iters: int, maxval: float = 1.0):
        self.iters = max(1, iters)
        self.maxval = maxval
        self.steps = 0

    def step(self):
        self.steps += 1

    @property
    def value(self):
        return self.maxval * min(1.0, self.steps / self.iters)


def build_model(model_config, encoder, observation_dimension, device):
    """Construct the latent model from config."""
    model_type = model_config.get("type", "sde")
    model_class = MODEL_MAP[model_type]

    kwargs = {
        "encoder": encoder,
        "observation_dimension": observation_dimension,
        "latent_dimension": model_config["latent_dimension"],
        "context_dimension": model_config["context_dimension"],
        "hidden_dimension": model_config["hidden_dimension"],
        "observation_std": model_config.get("observation_std", 0.01),
    }
    if model_type == "sve":
        kwargs["n_components"] = model_config.get("n_components", 4)
        kwargs["gamma_min"] = model_config.get("gamma_min", 0.1)
        kwargs["gamma_max"] = model_config.get("gamma_max", 10.0)

    return model_class(**kwargs).to(device)
