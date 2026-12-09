import torch
import torchsde
from torch import nn


class LatentNeuralSDE(nn.Module):
    sde_type = "ito"
    noise_type = "diagonal"

    def __init__(
        self,
        encoder: nn.Module,
        observation_dimension: int,
        latent_dimension: int,
        context_dimension: int,
        hidden_dimension: int,
        observation_std: float = 0.01,
    ):
        super().__init__()

        self.observation_dimension = observation_dimension
        self.latent_dimension = latent_dimension
        self.context_dimension = context_dimension
        self.hidden_dimension = hidden_dimension
        self.observation_std = observation_std

        self.encoder = encoder
        self.decoder = nn.Linear(latent_dimension, observation_dimension)

        self.initial_prior_mean = nn.Parameter(torch.zeros(1, latent_dimension))
        self.initial_prior_logstd = nn.Parameter(torch.zeros(1, latent_dimension))
        self.initial_posterior_mean = nn.Linear(context_dimension, latent_dimension)
        self.initial_posterior_logstd = nn.Linear(context_dimension, latent_dimension)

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

    def prior_drift(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.drift_net(state)

    def posterior_drift(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        context = self.context_at(time)
        drift = self.prior_drift(time, state)
        diffusion = self.diffusion(time, state)
        control = self.control(state, context)
        return drift + diffusion * control

    def diffusion(self, time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.diffusion_net(state)

    def augmented_drift(
        self, time: torch.Tensor, augmented_state: torch.Tensor
    ) -> torch.Tensor:
        state = augmented_state[..., : self.latent_dimension]
        drift = self.posterior_drift(time, state)
        context = self.context_at(time)
        control = self.control(state, context)
        kl_rate = 0.5 * (control**2).sum(dim=-1, keepdim=True)
        return torch.cat([drift, kl_rate], dim=-1)

    def augmented_diffusion(
        self, time: torch.Tensor, augmented_state: torch.Tensor
    ) -> torch.Tensor:
        state = augmented_state[..., : self.latent_dimension]
        diffusion = self.diffusion(time, state)
        zero_column = diffusion.new_zeros(diffusion.size(0), 1)
        return torch.cat([diffusion, zero_column], dim=-1)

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
                initial_posterior_distribution, initial_prior_distribution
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
        posterior_path = augmented_path[..., : self.latent_dimension]

        kl_accumulated = augmented_path[..., -1]
        path_kl = (kl_accumulated[-1] - kl_accumulated[0]).mean()

        observation_mean = self.decoder(posterior_path)
        sse = ((observation_mean - observations) ** 2).sum(dim=(0, 2)).mean()
        # unweighted sum of squared errors (Gaussian likelihood of unit variance), Appendix B.2
        likelihood = -sse

        return initial_kl, path_kl, likelihood
