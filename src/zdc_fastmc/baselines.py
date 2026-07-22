"""Mandatory baselines the proposed model must beat (plan.md section 12.1).

B0: conditional histogram/parametric baseline. No learned spatial model at all -- a
binned lookup of the mean layer-fraction profile against incident energy, plus a
single fixed empirical per-channel occupancy template shared across every event.
Establishes the minimum credible speed/fidelity floor.

B1: independent hurdle MLP. Reuses the same global profile flow as the primary model,
but the per-cell spatial generator has no graph edges and no previous-layer context --
each cell is predicted independently from (event condition, static cell position).
Tests whether geometry-aware message passing and recurrence add value over the profile
model alone.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from .contracts import ShowerBatch
from .physics import derive_kinematics
from .geometry import Geometry
from .profile_flow import ConditionalProfile
from .mixture_dirichlet import alpha_from_logits, sample_mixture_dirichlet


@dataclass
class B0Template:
    """Fixed statistics fit on the training split only. Energy conditioning is a
    single linear regression of log(total visible energy) on log(incident energy) --
    the 'simple centroid/spread parameterization' plan.md 12.1 asks for, not a full
    binned histogram, but genuinely conditional (unlike a plain unconditional fit,
    which was this module's first version and produced a >1000% relative bias on
    held-out energies spanning a wide range -- see QA_REPORT.md)."""
    intercept: torch.Tensor            # scalar, a in log_total = a + b*log(E)
    slope: torch.Tensor                # scalar, b
    residual_std: torch.Tensor         # scalar, std of the regression residual
    mean_layer_fraction: torch.Tensor  # [65] ECAL then 64 HCAL layers, sums to 1
    ecal_occupancy: torch.Tensor       # [400] in [0,1], empirical hit probability per cell
    hcal_occupancy: torch.Tensor       # [64,100]


def fit_b0_template(p4: torch.Tensor, ecal: torch.Tensor, hcal: torch.Tensor, hcal_mask: torch.Tensor) -> B0Template:
    total = ecal.sum(-1) + hcal.sum((-1, -2))
    log_total = torch.log(torch.clamp(total, min=1e-8))
    log_e = torch.log(torch.clamp(p4[:, 0], min=1e-8))
    x = torch.stack([torch.ones_like(log_e), log_e], dim=-1)
    coeffs = torch.linalg.lstsq(x, log_total.unsqueeze(-1)).solution.squeeze(-1)
    intercept, slope = coeffs[0], coeffs[1]
    residual = log_total - (intercept + slope * log_e)

    layers = torch.cat([ecal.sum(-1, keepdim=True), hcal.sum(-1)], dim=-1)
    fractions = layers / torch.clamp(total.unsqueeze(-1), min=1e-12)
    return B0Template(
        intercept=intercept, slope=slope, residual_std=residual.std().clamp(min=1e-3),
        mean_layer_fraction=fractions.mean(0),
        ecal_occupancy=(ecal > 1e-6).float().mean(0),
        hcal_occupancy=(hcal > 1e-6).float().mean(0) * hcal_mask.float(),
    )


class B0ConditionalHistogram:
    """No trainable parameters beyond the fitted template; energy enters only through
    the linear log_total~log(E) regression -- everything else (layer profile,
    occupancy) is a single fixed shape shared by every event regardless of energy or
    angle."""
    def __init__(self, template: B0Template, hcal_mask: torch.Tensor):
        self.template = template
        self.hcal_mask = hcal_mask

    def sample(self, p4_gev: torch.Tensor, n_samples: int = 1, seed: int | None = None) -> ShowerBatch:
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)
        p4 = p4_gev.repeat_interleave(n_samples, dim=0)
        b = len(p4)
        t = self.template
        eps = torch.randn(b, generator=generator)
        log_e = torch.log(torch.clamp(p4[:, 0], min=1e-8))
        mean_log_total = t.intercept + t.slope * log_e
        total = torch.exp(mean_log_total + t.residual_std * eps)
        layers = total.unsqueeze(-1) * t.mean_layer_fraction.unsqueeze(0)

        ecal_hit = torch.rand(b, 400, generator=generator) < t.ecal_occupancy.unsqueeze(0)
        ecal_hit[~ecal_hit.any(-1), 0] = True
        ecal_frac = (ecal_hit.float() * t.ecal_occupancy.unsqueeze(0))
        ecal_frac = ecal_frac / torch.clamp(ecal_frac.sum(-1, keepdim=True), min=1e-12)
        ecal = layers[:, 0:1] * ecal_frac

        hcal = torch.zeros(b, 64, 100)
        for layer in range(64):
            occ = t.hcal_occupancy[layer]
            valid = self.hcal_mask[layer]
            hit = (torch.rand(b, 100, generator=generator) < occ.unsqueeze(0)) & valid.unsqueeze(0)
            has_budget = layers[:, layer + 1] > 0
            empty = (~hit.any(-1)) & has_budget
            if empty.any() and valid.any():
                hit[empty, torch.argmax(occ.masked_fill(~valid, -1))] = True
            frac = hit.float() * occ.unsqueeze(0)
            frac = frac / torch.clamp(frac.sum(-1, keepdim=True), min=1e-12)
            hcal[:, layer] = layers[:, layer + 1:layer + 2] * frac

        shower = ShowerBatch(ecal, hcal, self.hcal_mask)
        shower.validate()
        return shower


class _IndependentCellMLP(nn.Module):
    """Per-cell head with no message passing and no cross-cell interaction: every
    cell's logits depend only on (event condition, static cell xy, layer embedding)."""
    def __init__(self, cond_dim: int, pos_dim: int, hidden: int = 128, n_components: int = 3, n_layers_embed: int = 1):
        super().__init__()
        self.layer_emb = nn.Embedding(max(n_layers_embed, 1), 8) if n_layers_embed > 1 else None
        in_dim = cond_dim + pos_dim + (8 if self.layer_emb is not None else 0)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.hit = nn.Linear(hidden, 1)
        self.alpha = nn.Linear(hidden, n_components)
        self.pool = nn.Linear(hidden, n_components)

    def forward(self, c: torch.Tensor, xy: torch.Tensor, layer_idx: torch.Tensor | None = None):
        b, n, _ = xy.shape
        cc = c.unsqueeze(1).expand(-1, n, -1)
        feats = [cc, xy]
        if self.layer_emb is not None and layer_idx is not None:
            le = self.layer_emb(layer_idx).unsqueeze(1).expand(-1, n, -1)
            feats.append(le)
        h = self.net(torch.cat(feats, dim=-1))
        hit_logits = self.hit(h).squeeze(-1)
        alpha_raw = self.alpha(h).transpose(1, 2)
        omega_logits = self.pool(h.mean(dim=1))
        return hit_logits, alpha_raw, omega_logits


class B1IndependentHurdleMLP(nn.Module):
    """Same global profile flow as the primary model; per-cell spatial generation has
    no graph edges and no previous-layer context (isolates the value of geometry-aware
    message passing + recurrence, per plan.md 12.1)."""
    def __init__(self, geometry: Geometry, cond_dim: int = 128, n_components: int = 3):
        super().__init__()
        self.geometry = geometry
        self.encoder = nn.Sequential(nn.Linear(11, 256), nn.SiLU(), nn.Linear(256, cond_dim))
        self.profile = ConditionalProfile(cond_dim)
        self.ecal_head = _IndependentCellMLP(cond_dim, 2, n_components=n_components, n_layers_embed=1)
        self.hcal_head = _IndependentCellMLP(cond_dim, 2, n_components=n_components, n_layers_embed=64)

    def condition(self, p4: torch.Tensor) -> torch.Tensor:
        return self.encoder(derive_kinematics(p4))

    @torch.no_grad()
    def sample(self, p4_gev: torch.Tensor, n_samples: int = 1, seed: int | None = None) -> ShowerBatch:
        p4 = p4_gev.repeat_interleave(n_samples, dim=0)
        c = self.condition(p4)
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)
        _, _, budgets = self.profile.sample(c, generator)

        ecal_xy = self.geometry.ecal_xy_cm.unsqueeze(0).expand(len(p4), -1, -1)
        logits, alpha_raw, omega_logits = self.ecal_head(c, ecal_xy)
        probs = torch.sigmoid(logits)
        hit = torch.rand(probs.shape, generator=generator) < probs
        hit[~hit.any(-1) & (budgets[:, 0] > 0), 0] = True
        frac = sample_mixture_dirichlet(torch.softmax(omega_logits, -1), alpha_from_logits(alpha_raw), hit, generator)
        ecal = budgets[:, 0:1] * frac

        mask = self.geometry.hcal_mask
        hcal_xy = self.geometry.hcal_xy_cm
        hcal = torch.zeros(len(p4), 64, 100)
        for layer in range(64):
            li = torch.full((len(p4),), layer, dtype=torch.long)
            xy = hcal_xy[layer].unsqueeze(0).expand(len(p4), -1, -1)
            logits, alpha_raw, omega_logits = self.hcal_head(c, xy, li)
            valid = mask[layer].unsqueeze(0)
            probs = torch.sigmoid(logits).masked_fill(~valid, 0)
            hit = (torch.rand(probs.shape, generator=generator) < probs) & valid
            budget = budgets[:, layer + 1]
            empty = (~hit.any(-1)) & (budget > 0)
            if empty.any():
                hit[empty, torch.argmax(probs.masked_fill(~valid, -1)[empty], dim=-1)] = True
            frac = sample_mixture_dirichlet(torch.softmax(omega_logits, -1), alpha_from_logits(alpha_raw), hit, generator)
            hcal[:, layer] = (budget.unsqueeze(-1) * frac).masked_fill(~valid, 0)

        shower = ShowerBatch(ecal, hcal, mask)
        shower.validate()
        return shower
