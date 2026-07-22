from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .mixture_dirichlet import mixture_dirichlet_log_prob


@dataclass
class LossBreakdown:
    total: torch.Tensor
    profile_nll: torch.Tensor
    hit_bce: torch.Tensor
    positive_energy_nll: torch.Tensor
    kl: torch.Tensor
    observable: torch.Tensor


def gaussian_kl(mu_q: torch.Tensor, sigma_q: torch.Tensor, mu_p: torch.Tensor, sigma_p: torch.Tensor) -> torch.Tensor:
    """KL(N(mu_q,sigma_q^2) || N(mu_p,sigma_p^2)), summed over the last dim, per-batch-element."""
    var_q = sigma_q.square()
    var_p = sigma_p.square()
    kl = torch.log(sigma_p / sigma_q) + (var_q + (mu_q - mu_p).square()) / (2 * var_p) - 0.5
    return kl.sum(dim=-1)


def kl_warmup_beta(step: int, total_steps: int, warmup_fraction: float = 0.2) -> float:
    warmup_steps = max(1, int(warmup_fraction * total_steps))
    return min(1.0, step / warmup_steps)


def weighted_hit_bce(logits, target, mask=None, max_pos_weight: float = 50.0):
    target = target.to(logits.dtype)
    if mask is not None:
        mask = mask.bool().expand_as(target)
        logits, target = logits[mask], target[mask]
    positives = target.sum()
    negatives = target.numel() - positives
    pos_weight = torch.clamp(negatives / torch.clamp(positives, min=1), 1, max_pos_weight)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def positive_log_normal_nll(log_mu, raw_sigma, energy, hit, mask=None):
    selected = hit.bool()
    if mask is not None:
        selected = selected & mask.bool().expand_as(selected)
    if selected.sum() == 0:
        return log_mu.sum() * 0
    y = torch.log(torch.clamp(energy[selected], min=1e-12))
    mu = log_mu[selected]
    sigma = F.softplus(raw_sigma[selected]) + 1e-4
    return (torch.log(sigma) + 0.5 * ((y - mu) / sigma).square() +
            0.5 * torch.log(torch.tensor(2 * torch.pi, device=y.device))).mean()


def mixture_dirichlet_nll(alpha_raw: torch.Tensor, omega_logits: torch.Tensor,
                          true_energy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """NLL of a K-component mixture-Dirichlet over energy fractions.

    alpha_raw: [...,K,N] raw concentration logits; omega_logits: [...,K]; true_energy,
    mask: [...,N] (mask already combines the hurdle hit indicator with the static
    geometry validity mask -- pass the AND of both). Leading dims are flattened, so
    this works uniformly for ECAL (no leading layer dim) and HCAL ([B,64,...]).
    """
    from .mixture_dirichlet import alpha_from_logits
    k, n = alpha_raw.shape[-2], alpha_raw.shape[-1]
    alpha_raw = alpha_raw.reshape(-1, k, n)
    omega_logits = omega_logits.reshape(-1, k)
    true_energy = true_energy.reshape(-1, n)
    mask = mask.reshape(-1, n)

    alpha = alpha_from_logits(alpha_raw)
    omega = torch.softmax(omega_logits, dim=-1)
    budget = (true_energy * mask.to(true_energy.dtype)).sum(dim=-1, keepdim=True)
    r = true_energy / torch.clamp(budget, min=1e-12)
    log_prob = mixture_dirichlet_log_prob(omega, alpha, r, mask)
    has_active = mask.any(dim=-1)
    if not has_active.any():
        return log_prob.sum() * 0
    return -log_prob[has_active].mean()


def differentiable_observable_loss(ecal_pred, hcal_pred, ecal_true, hcal_true):
    pred_total = ecal_pred.sum(-1) + hcal_pred.sum((-1, -2))
    true_total = ecal_true.sum(-1) + hcal_true.sum((-1, -2))
    pred_profile = torch.cat([ecal_pred.sum(-1, keepdim=True), hcal_pred.sum(-1)], dim=-1)
    true_profile = torch.cat([ecal_true.sum(-1, keepdim=True), hcal_true.sum(-1)], dim=-1)
    scale = torch.clamp(true_total.mean(), min=1e-6)
    total_term = F.smooth_l1_loss(pred_total / scale, true_total / scale)
    pred_fraction = pred_profile / torch.clamp(pred_total.unsqueeze(-1), min=1e-8)
    true_fraction = true_profile / torch.clamp(true_total.unsqueeze(-1), min=1e-8)
    profile_term = F.smooth_l1_loss(pred_fraction, true_fraction)
    return total_term + profile_term


def compose_loss(profile_nll, hit_bce, positive_energy_nll, kl, observable,
                 lambda_hit=1.0, lambda_energy=1.0, beta_kl=1.0, lambda_obs=0.05):
    components = [profile_nll, hit_bce, positive_energy_nll, kl, observable]
    if not all(torch.isfinite(x).all() for x in components):
        raise FloatingPointError('NaN/Inf in loss component')
    total = (profile_nll + lambda_hit * hit_bce + lambda_energy * positive_energy_nll
            + beta_kl * kl + lambda_obs * observable)
    return LossBreakdown(total, profile_nll, hit_bce, positive_energy_nll, kl, observable)
