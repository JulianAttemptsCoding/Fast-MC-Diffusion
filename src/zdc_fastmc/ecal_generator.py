from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .mixture_dirichlet import alpha_from_logits, sample_mixture_dirichlet

N_DIRICHLET_COMPONENTS = 3
# See profile_flow.py's MIN_SCALE: a 1e-4 floor lets the latent's predicted sigma
# collapse near zero at random init, which can blow up gaussian_kl's (mu_q-mu_p)^2 /
# (2*sigma_p^2) term to the hundreds of millions (observed empirically). 0.1 keeps KL
# bounded to a stable range during early training.
MIN_LATENT_SIGMA = 0.1


class ECALGenerator(nn.Module):
    """Conditional residual CNN with hurdle and mixture-Dirichlet fraction heads.

    Carries a learned conditional latent prior p_psi(z|c) and, for training only, a
    posterior q_phi(z|c, ecal_true) that observes the true target. Sampling uses the
    prior; teacher-forced training uses a reparameterized draw from the posterior and
    reports KL(q||p) for the loss (see losses.gaussian_kl).
    """
    def __init__(self, cond_dim: int = 128, latent_dim: int = 16, width: int = 64,
                n_components: int = N_DIRICHLET_COMPONENTS):
        super().__init__()
        self.latent_dim = latent_dim
        self.width = width
        self.n_components = n_components
        self.fc = nn.Linear(cond_dim + latent_dim, width * 20 * 20)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU(),
                nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU(),
            ) for _ in range(3)
        ])
        self.hit = nn.Conv2d(width, 1, 1)
        self.alpha_head = nn.Conv2d(width, n_components, 1)
        self.omega_head = nn.Linear(width, n_components)

        self.prior_net = nn.Sequential(nn.Linear(cond_dim, 128), nn.SiLU(), nn.Linear(128, 2 * latent_dim))
        self.true_encoder = nn.Sequential(nn.Linear(400, 64), nn.SiLU())
        self.posterior_net = nn.Sequential(nn.Linear(cond_dim + 64, 128), nn.SiLU(), nn.Linear(128, 2 * latent_dim))

    def prior(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, raw_sigma = self.prior_net(c).chunk(2, dim=-1)
        return mu, F.softplus(raw_sigma) + MIN_LATENT_SIGMA

    def posterior(self, c: torch.Tensor, ecal_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        summary = self.true_encoder(torch.log1p(ecal_true))
        mu, raw_sigma = self.posterior_net(torch.cat([c, summary], dim=-1)).chunk(2, dim=-1)
        return mu, F.softplus(raw_sigma) + MIN_LATENT_SIGMA

    def forward(self, c: torch.Tensor, z: torch.Tensor):
        """Returns (hit_logits [B,400], alpha_raw [B,K,400], omega_logits [B,K])."""
        h = self.fc(torch.cat([c, z], dim=-1)).reshape(-1, self.width, 20, 20)
        for block in self.blocks:
            h = h + block(h)
        hit_logits = self.hit(h).flatten(1)
        alpha_raw = self.alpha_head(h).flatten(2)  # [B,K,400]
        pooled = h.mean(dim=(-1, -2))
        omega_logits = self.omega_head(pooled)
        return hit_logits, alpha_raw, omega_logits

    def sample(self, c, z, budget, generator=None):
        logits, alpha_raw, omega_logits = self(c, z)
        probs = torch.sigmoid(logits)
        hit = torch.rand(probs.shape, device=probs.device, generator=generator) < probs
        empty = (~hit.any(dim=-1)) & (budget > 0)
        if empty.any():
            hit[empty, torch.argmax(probs[empty], dim=-1)] = True
        alpha = alpha_from_logits(alpha_raw)
        omega = torch.softmax(omega_logits, dim=-1)
        frac = sample_mixture_dirichlet(omega, alpha, hit, generator=generator)
        energy = budget.unsqueeze(-1) * frac
        return energy, logits, alpha_raw, omega_logits
