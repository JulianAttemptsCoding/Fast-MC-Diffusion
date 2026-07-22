from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from .contracts import EventCondition, ShowerBatch
from .physics import derive_kinematics
from .geometry import Geometry, synthetic_geometry, neighbor_list_from_adjacency
from .profile_flow import ConditionalProfile
from .ecal_generator import ECALGenerator
from .hcal_generator import HCALGenerator
from .losses import gaussian_kl
from .mixture_dirichlet import alpha_from_logits, sample_mixture_dirichlet


@dataclass
class TeacherForcedOutputs:
    profile_log_prob: torch.Tensor
    ecal_hit_logits: torch.Tensor
    ecal_alpha_raw: torch.Tensor      # [B,K,400]
    ecal_omega_logits: torch.Tensor   # [B,K]
    hcal_hit_logits: torch.Tensor     # [B,64,100]
    hcal_alpha_raw: torch.Tensor      # [B,64,K,100]
    hcal_omega_logits: torch.Tensor   # [B,64,K]
    kl_per_layer: torch.Tensor        # [B, 65] -- ECAL then 64 HCAL layers, KL(q||p) per event


def _reparameterize(mu: torch.Tensor, sigma: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
    return mu + sigma * eps


class ZDCFastMC(nn.Module):
    hcal_neighbor_idx: torch.Tensor
    hcal_neighbor_mask: torch.Tensor

    def __init__(self, geometry: Geometry | None = None, cond_dim: int = 128,
                 latent_dim: int = 16, hcal_width: int = 128, message_blocks: int = 4):
        super().__init__()
        self.geometry = geometry or synthetic_geometry()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(nn.Linear(11, 256), nn.SiLU(), nn.Linear(256, cond_dim))
        self.profile = ConditionalProfile(cond_dim)
        self.ecal = ECALGenerator(cond_dim, latent_dim)
        self.hcal = HCALGenerator(cond_dim, latent_dim, width=hcal_width, message_blocks=message_blocks)

        # Sparse neighbor list, precomputed once from the static adjacency -- avoids
        # ever materializing an O(N^2) edge tensor in the message-passing hot path.
        max_degree = int(self.geometry.hcal_adjacency.sum(dim=-1).max().item())
        idx_list, mask_list = zip(*[
            neighbor_list_from_adjacency(self.geometry.hcal_adjacency[layer], max_degree)
            for layer in range(64)
        ])
        self.register_buffer("hcal_neighbor_idx", torch.stack(idx_list))    # [64,100,K]
        self.register_buffer("hcal_neighbor_mask", torch.stack(mask_list))  # [64,100,K]

    def condition(self, p4: torch.Tensor) -> torch.Tensor:
        return self.encoder(derive_kinematics(p4))

    def teacher_forced(self, p4: torch.Tensor, ecal_true: torch.Tensor, hcal_true: torch.Tensor,
                       generator: torch.Generator | None = None, true_context_prob: float = 1.0) -> TeacherForcedOutputs:
        """true_context_prob=1.0 is pure teacher forcing (every layer conditions on the
        true previous-layer energy). Lower values implement the scheduled-sampling
        curriculum required by one_shot_prompt.md: per event, each layer instead
        conditions on the model's *own* sampled energy for the previous layer (budget-
        anchored to that layer's true total, since the profile/budget model is trained
        separately via profile_nll -- only the spatial pattern becomes self-generated).
        Without this, the model never learns to condition on its own imperfect output,
        which is exactly the exposure-bias failure mode plan.md's Risk 5 predicts: good
        teacher-forced loss, degrading free-running rollout quality (observed
        empirically in the first pilot training run before this was implemented).
        Generated context is detached before being fed to the next layer (plan.md 10)."""
        c = self.condition(p4)
        total = ecal_true.sum(-1) + hcal_true.sum((-1, -2))
        layers = torch.cat([ecal_true.sum(-1, keepdim=True), hcal_true.sum(-1)], dim=-1)
        fractions = layers / torch.clamp(total.unsqueeze(-1), min=1e-12)
        profile_log_prob = self.profile.log_prob(total, fractions, c)

        mu_p0, sigma_p0 = self.ecal.prior(c)
        mu_q0, sigma_q0 = self.ecal.posterior(c, ecal_true)
        z0 = _reparameterize(mu_q0, sigma_q0, generator)
        kl_ecal = gaussian_kl(mu_q0, sigma_q0, mu_p0, sigma_p0)
        ecal_hit_logits, ecal_alpha_raw, ecal_omega_logits = self.ecal(c, z0)

        geom = self.geometry
        hxy = geom.hcal_xy_cm.to(c.device)
        mask = geom.hcal_mask.to(c.device)
        state = torch.zeros(len(c), self.hcal.width, device=c.device)
        prev_summary = torch.zeros_like(state)
        prev_energy = torch.zeros(len(c), 100, device=c.device)
        hs, halpha, homega, kls = [], [], [], [kl_ecal]
        for layer in range(64):
            li = torch.full((len(c),), layer, device=c.device, dtype=torch.long)
            mu_p, sigma_p = self.hcal.prior(c, li, prev_energy, prev_summary)
            mu_q, sigma_q = self.hcal.posterior(c, li, prev_energy, prev_summary, hcal_true[:, layer])
            z = _reparameterize(mu_q, sigma_q, generator)
            kls.append(gaussian_kl(mu_q, sigma_q, mu_p, sigma_p))
            xy = hxy[layer].unsqueeze(0).expand(len(c), -1, -1)
            logits, alpha_raw, omega_logits, state, prev_summary = self.hcal.forward_layer(
                c, z, li, xy, self.hcal_neighbor_idx[layer], self.hcal_neighbor_mask[layer],
                prev_energy, prev_summary, state
            )
            valid = mask[layer].unsqueeze(0)
            hs.append(logits.masked_fill(~valid, -30.0))
            halpha.append(alpha_raw)
            homega.append(omega_logits)

            true_energy = hcal_true[:, layer]
            if true_context_prob >= 1.0:
                prev_energy = true_energy
            else:
                use_true = torch.rand(len(c), device=c.device, generator=generator) < true_context_prob
                probs = torch.sigmoid(logits)
                hit_sample = (torch.rand(probs.shape, device=probs.device, generator=generator) < probs) & valid
                empty = (~hit_sample.any(-1)) & (true_energy.sum(-1) > 0)
                if empty.any():
                    masked_probs = probs.masked_fill(~valid, -1)
                    hit_sample[empty, torch.argmax(masked_probs[empty], dim=-1)] = True
                alpha = alpha_from_logits(alpha_raw)
                omega = torch.softmax(omega_logits, dim=-1)
                frac = sample_mixture_dirichlet(omega, alpha, hit_sample, generator=generator)
                budget = true_energy.sum(-1, keepdim=True)
                generated_energy = (budget * frac).masked_fill(~valid, 0)
                prev_energy = torch.where(use_true.unsqueeze(-1), true_energy, generated_energy)
            prev_energy = prev_energy.detach()
        return TeacherForcedOutputs(
            profile_log_prob, ecal_hit_logits, ecal_alpha_raw, ecal_omega_logits,
            torch.stack(hs, 1), torch.stack(halpha, 1), torch.stack(homega, 1),
            torch.stack(kls, 1),
        )

    @torch.no_grad()
    def sample(self, p4_gev: torch.Tensor, vertex_cm=None, n_samples: int = 1,
               seed: int | None = None) -> ShowerBatch:
        cond = EventCondition(p4_gev, vertex_cm)
        cond.validate()
        p4 = p4_gev.repeat_interleave(n_samples, dim=0)
        c = self.condition(p4)
        generator = torch.Generator(device=p4.device)
        if seed is not None:
            generator.manual_seed(seed)
        _, _, budgets = self.profile.sample(c, generator)
        mu_p0, sigma_p0 = self.ecal.prior(c)
        z = _reparameterize(mu_p0, sigma_p0, generator)
        ecal, _, _, _ = self.ecal.sample(c, z, budgets[:, 0], generator=generator)
        geom = self.geometry
        hxy = geom.hcal_xy_cm.to(p4.device)
        mask = geom.hcal_mask.to(p4.device)
        output = []
        state = torch.zeros(len(p4), self.hcal.width, device=p4.device)
        prev_summary = torch.zeros_like(state)
        prev_energy = torch.zeros(len(p4), 100, device=p4.device)
        for layer in range(64):
            li = torch.full((len(p4),), layer, device=p4.device, dtype=torch.long)
            mu_p, sigma_p = self.hcal.prior(c, li, prev_energy, prev_summary)
            z = _reparameterize(mu_p, sigma_p, generator)
            xy = hxy[layer].unsqueeze(0).expand(len(p4), -1, -1)
            valid = mask[layer].unsqueeze(0).expand(len(p4), -1)
            energy, _, _, _, state, prev_summary = self.hcal.sample_layer(
                c, z, li, xy, self.hcal_neighbor_idx[layer], self.hcal_neighbor_mask[layer],
                valid, budgets[:, layer + 1], prev_energy, prev_summary, state, generator=generator
            )
            output.append(energy)
            prev_energy = energy
        shower = ShowerBatch(ecal, torch.stack(output, dim=1), mask)
        shower.validate()
        return shower
