import math

import torch
import torchsde
from torch import nn


class LatentNeuralSVE(nn.Module):
    sde_type = "ito"
    noise_type = "general"

    def __init__(
        self,
        encoder: nn.Module,
        observation_dimension: int,
        latent_dimension: int,
        context_dimension: int,
        hidden_dimension: int,
        observation_std: float = 0.01,
        n_components: int = 4,
        gamma_min: float = 0.01,
        gamma_max: float = 100.0,
    ):
        super().__init__()

        self.observation_dimension = observation_dimension
        self.latent_dimension = latent_dimension
        self.context_dimension = context_dimension
        self.hidden_dimension = hidden_dimension
        self.observation_std = observation_std
        self.n_components = n_components
        self.state_dimension = n_components * latent_dimension

        self.encoder = encoder
        self.decoder = nn.Linear(latent_dimension, observation_dimension)

        self.initial_prior_mean = nn.Parameter(torch.zeros(1, self.state_dimension))
        self.initial_prior_logstd = nn.Parameter(torch.zeros(1, self.state_dimension))
        self.initial_posterior_mean = nn.Linear(context_dimension, self.state_dimension)
        self.initial_posterior_logstd = nn.Linear(
            context_dimension, self.state_dimension
        )

        self.drift_net = nn.Sequential(
            nn.Linear(latent_dimension, hidden_dimension),
            nn.Softplus(),
            nn.Linear(hidden_dimension, latent_dimension),
        )
        self.control_net = nn.Sequential(
            nn.Linear(latent_dimension + context_dimension, hidden_dimension),
            nn.Softplus(),
            nn.Linear(hidden_dimension, latent_dimension),
        )
        self.diffusion_net = nn.Sequential(
            nn.Linear(latent_dimension, hidden_dimension),
            nn.Softplus(),
            nn.Linear(hidden_dimension, latent_dimension),
            nn.Softplus(),
        )

        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.log_gammas = nn.Parameter(
            torch.linspace(math.log(gamma_min), math.log(gamma_max), n_components)
        )
        self.log_weights = nn.Parameter(
            -math.log(n_components) * torch.ones(n_components)
        )

        self.context = None

    def contextualise(self, time_steps: torch.Tensor, context: torch.Tensor) -> None:
        self.context = time_steps, context

    def context_at(self, time: torch.Tensor) -> torch.Tensor:
        time_steps, context = self.context
        index = torch.clamp(
            torch.searchsorted(time_steps, time, right=True),
            max=len(time_steps) - 1,
        )
        return context[index]

    def control(self, state: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.control_net(torch.cat([state, context], dim=-1))

    @property
    def gammas(self) -> torch.Tensor:
        return self.log_gammas.exp()

    @property
    def weights(self) -> torch.Tensor:
        return self.log_weights.exp()

    def reconstruct(self, state: torch.Tensor) -> torch.Tensor:
        return state.view(-1, self.n_components, self.latent_dimension).sum(dim=1)

    def prior_drift(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        markov_approximation = self.reconstruct(state)
        drift = self.drift_net(markov_approximation)  # (batch_size, latent_dimension)
        state = state.view(
            -1, self.n_components, self.latent_dimension
        )  # (batch_size, n_components, latent_dimension)
        gammas = self.gammas.view(
            1, self.n_components, 1
        )  # (1, n_components, 1) for broadcasting
        weights = self.weights.view(
            1, self.n_components, 1
        )  # (1, n_components, 1) for broadcasting
        drift = -gammas * state + weights * drift.unsqueeze(
            1
        )  # (batch_size, n_components, latent_dimension)
        return drift.view(-1, self.state_dimension)  # (batch_size, state_dimension)

    def posterior_drift(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        context = self.context_at(time)  # (batch, context_dimension)
        markov_approximation = self.reconstruct(state)  # (batch, latent_dimension)
        drift = self.drift_net(markov_approximation)  # (batch, latent_dimension)
        state = state.view(
            -1, self.n_components, self.latent_dimension
        )  # (batch_size, n_components, latent_dimension)
        gammas = self.gammas.view(
            1, self.n_components, 1
        )  # (1, n_components, 1) for broadcasting
        weights = self.weights.view(
            1, self.n_components, 1
        )  # (1, n_components, 1) for broadcasting
        diffusion = self.diffusion_net(
            markov_approximation
        )  # (batch, latent_dimension)
        control = self.control(
            markov_approximation, context
        )  # (batch, latent_dimension)
        drift = -gammas * state + weights * (drift + diffusion * control).unsqueeze(
            1
        )  # (batch_size, n_components, latent_dimension)
        return drift.view(-1, self.state_dimension)  # (batch_size, state_dimension)

    def diffusion(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        markov_approximation = self.reconstruct(state)  # (batch_size, latent_dimension)
        sigma = self.diffusion_net(
            markov_approximation
        )  # (batch_size, latent_dimension)
        weights = self.weights.view(
            1, self.n_components, 1, 1
        )  # (1, n_components, 1, 1) for broadcasting
        diagonal_sigma = torch.diag_embed(sigma).unsqueeze(
            1
        )  # (batch_size, 1, latent_dimension, latent_dimension)
        diffusion = (
            weights * diagonal_sigma
        )  # (batch_size, n_components, latent_dimension, latent_dimension)
        return diffusion.reshape(
            -1, self.state_dimension, self.latent_dimension
        )  # (batch_size, state_dimension, latent_dimension)

    def augmented_drift(
        self, time: torch.Tensor, augmented_state: torch.Tensor
    ) -> torch.Tensor:
        state = augmented_state[..., : self.state_dimension]  # (batch, state_dimension)
        drift = self.posterior_drift(time, state)  # (batch, state_dimension)
        context = self.context_at(time)  # (batch, context_dimension)
        markov_approximation = self.reconstruct(state)  # (batch, latent_dimension)
        control = self.control(
            markov_approximation, context
        )  # (batch, latent_dimension)
        kl_rate = 0.5 * (control**2).sum(dim=-1, keepdim=True)  # (batch, 1)
        return torch.cat([drift, kl_rate], dim=-1)  # (batch, state_dimension + 1)

    def augmented_diffusion(
        self, time: torch.Tensor, augmented_state: torch.Tensor
    ) -> torch.Tensor:
        state = augmented_state[..., : self.state_dimension]  # (batch, state_dimension)
        diffusion = self.diffusion(
            time, state
        )  # (batch, state_dimension, latent_dimension)
        zero_row = diffusion.new_zeros(
            diffusion.size(0), 1, self.latent_dimension
        )  # (batch, 1, latent_dimension)
        return torch.cat(
            [diffusion, zero_row], dim=1
        )  # (batch, state_dimension + 1, latent_dimension)

    def forward(
        self,
        time_steps: torch.Tensor,
        observations: torch.Tensor,
        adjoint: bool = False,
        method: str = "euler",
    ):
        context = self.encoder(observations, time_steps)
        self.contextualise(time_steps, context)

        initial_posterior_mean = self.initial_posterior_mean(context[0])
        initial_posterior_logstd = self.initial_posterior_logstd(context[0])
        initial_posterior_distribution = torch.distributions.Normal(
            initial_posterior_mean, initial_posterior_logstd.exp()
        )
        initial_prior_distribution = torch.distributions.Normal(
            self.initial_prior_mean, self.initial_prior_logstd.exp()
        )

        initial_kl = (
            torch.distributions.kl_divergence(
                initial_posterior_distribution,
                initial_prior_distribution,
            )
            .sum(dim=-1)
            .mean()
        )

        initial_state = (
            initial_posterior_mean
            + initial_posterior_logstd.exp() * torch.randn_like(initial_posterior_mean)
        )
        augmented_initial_state = torch.cat(
            [
                initial_state,
                initial_state.new_zeros(initial_state.size(0), 1),
            ],
            dim=-1,
        )

        sdeint_fn = torchsde.sdeint_adjoint if adjoint else torchsde.sdeint
        kwargs = {
            "method": method,
            "dt": time_steps[1] - time_steps[0],
            "names": {"drift": "augmented_drift", "diffusion": "augmented_diffusion"},
        }
        augmented_path = sdeint_fn(self, augmented_initial_state, time_steps, **kwargs)
        posterior_path = augmented_path[..., : self.state_dimension]

        time_horizon, batch_size, _ = posterior_path.shape
        posterior_volterra_path = posterior_path.view(
            time_horizon, batch_size, self.n_components, self.latent_dimension
        ).sum(dim=2)  # (time_horizon, batch_size, latent_dimension)

        kl_accumulated = augmented_path[..., -1]
        path_kl = (kl_accumulated[-1] - kl_accumulated[0]).mean()

        observation_mean = self.decoder(posterior_volterra_path)
        sse = ((observation_mean - observations) ** 2).sum(dim=(0, 2)).mean()
        # unweighted sum of squared errors (Gaussian likelihood of unit variance), Appendix B.2
        likelihood = -sse

        return initial_kl, path_kl, likelihood
