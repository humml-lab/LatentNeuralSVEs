import torch
from torch import nn


class LinearEncoder(nn.Module):
    def __init__(self, observation_dimension: int, context_dimension: int):
        super().__init__()
        self.linear = nn.Linear(observation_dimension, context_dimension)

    def forward(
        self, observations: torch.Tensor, time_steps: torch.Tensor = None
    ) -> torch.Tensor:
        return self.linear(observations)


class GRUEncoder(nn.Module):
    def __init__(
        self, observation_dimension: int, hidden_dimension: int, context_dimension: int
    ):
        super().__init__()
        self.gru = nn.GRU(observation_dimension, hidden_dimension, batch_first=False)
        self.linear = nn.Linear(hidden_dimension, context_dimension)

    def forward(
        self, observations: torch.Tensor, time_steps: torch.Tensor = None
    ) -> torch.Tensor:
        output, _ = self.gru(observations.flip(0))
        return self.linear(output).flip(0)


class CDEVectorField(nn.Module):
    """Vector field f_θ: R^hidden → R^{hidden × input_channels} of the neural CDE."""

    def __init__(self, hidden_dimension: int, input_channels: int):
        super().__init__()
        self.hidden_dimension = hidden_dimension
        self.input_channels = input_channels
        self.network = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.Tanh(),
            nn.Linear(hidden_dimension, hidden_dimension * input_channels),
        )

    def forward(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.network(state).view(
            state.shape[0], self.hidden_dimension, self.input_channels
        )


class CDEEncoder(nn.Module):
    """Neural controlled differential equation encoder (not used in the paper).

    The observations, with time as an extra channel, are interpolated by a
    natural cubic spline X and drive dZ = f_θ(Z) dX. Like the GRU encoder it
    runs backwards in time, so the context at t summarises the observations
    after t. Needs `pip install torchcde`.
    """

    def __init__(
        self, observation_dimension: int, hidden_dimension: int, context_dimension: int
    ):
        super().__init__()
        input_channels = observation_dimension + 1  # time channel
        self.vector_field = CDEVectorField(hidden_dimension, input_channels)
        self.initial = nn.Linear(input_channels, hidden_dimension)
        self.linear = nn.Linear(hidden_dimension, context_dimension)

    def forward(
        self, observations: torch.Tensor, time_steps: torch.Tensor
    ) -> torch.Tensor:
        import torchcde  # optional dependency, only needed for this encoder

        T, batch_size, _ = observations.shape
        time_channel = time_steps.view(T, 1, 1).expand(T, batch_size, 1)
        path = torch.cat([time_channel, observations.flip(0)], dim=-1)
        path = path.permute(1, 0, 2).contiguous()  # torchcde: [batch, time, channels]
        coefficients = torchcde.natural_cubic_spline_coeffs(path, t=time_steps)
        spline = torchcde.CubicSpline(coefficients, t=time_steps)
        initial_state = self.initial(spline.evaluate(time_steps[0]))
        states = torchcde.cdeint(
            X=spline,
            func=self.vector_field,
            z0=initial_state,
            t=time_steps,
            method="dopri5",
        )  # [batch, time, hidden]
        return self.linear(states.permute(1, 0, 2)).flip(0)
