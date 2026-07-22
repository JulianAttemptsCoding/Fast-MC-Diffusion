"""K-component mixture-Dirichlet distribution over an active-cell simplex.

Implements section 7.6 of plan.md: for a layer with active-cell set A (from the hurdle
mask), the positive-energy fractions r_A sum to 1 and are modeled as a mixture of K
Dirichlet distributions, each with per-cell concentration parameters. Inactive cells
carry no mass and are excluded from the simplex, not zero-padded into it -- a zero-
padded entry would corrupt the Dirichlet normalization.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

ALPHA_MIN = 0.05


def alpha_from_logits(raw: torch.Tensor, alpha_min: float = ALPHA_MIN) -> torch.Tensor:
    return F.softplus(raw) + alpha_min


def sample_mixture_dirichlet(omega: torch.Tensor, alpha: torch.Tensor, mask: torch.Tensor,
                             generator: torch.Generator | None = None) -> torch.Tensor:
    """omega: [B,K] mixture weights (softmax'd). alpha: [B,K,N] concentrations.
    mask: [B,N] bool, True where the cell is active (has mass). Returns r: [B,N],
    zero outside mask, summing to 1 over the active set per event (or all-zero if
    an event has no active cells).
    """
    b, k, n = alpha.shape
    component = torch.multinomial(omega, 1, generator=generator).squeeze(-1)  # [B]
    alpha_selected = alpha.gather(1, component.view(b, 1, 1).expand(b, 1, n)).squeeze(1)  # [B,N]
    alpha_masked = torch.where(mask, alpha_selected, torch.ones_like(alpha_selected))
    gamma = torch._standard_gamma(alpha_masked) if generator is None else torch.distributions.Gamma(
        alpha_masked, torch.ones_like(alpha_masked)
    ).sample()
    gamma = gamma * mask.to(gamma.dtype)
    total = gamma.sum(dim=-1, keepdim=True)
    has_active = (mask.sum(dim=-1, keepdim=True) > 0)
    r = torch.where(has_active, gamma / torch.clamp(total, min=1e-12), torch.zeros_like(gamma))
    return r


def mixture_dirichlet_log_prob(omega: torch.Tensor, alpha: torch.Tensor, r: torch.Tensor,
                               mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """log p(r_A) under the K-component mixture, summed only over active cells (mask).
    omega: [B,K], alpha: [B,K,N], r: [B,N] (must sum to ~1 over active cells), mask: [B,N] bool.
    Returns [B]. Events with no active cells get log_prob 0 (handled by the caller via
    the hurdle/occupancy loss, not double-counted here).
    """
    has_active = mask.any(dim=-1)  # [B]
    maskf = mask.to(alpha.dtype).unsqueeze(1)  # [B,1,N]
    r_safe = torch.clamp(r, min=eps).unsqueeze(1)  # [B,1,N]
    log_r = torch.log(r_safe) * maskf
    alpha_sum = (alpha * maskf).sum(dim=-1)  # [B,K]
    # lgamma(0) = +inf whenever a row has no active cells (alpha_sum==0 there).
    # torch.where below discards that row's *forward* value, but autograd still
    # backprops through the discarded branch -- an unguarded +inf here poisons every
    # upstream gradient with NaN even though the row never influences the loss.
    # Guard the input before lgamma sees it, not just the output after.
    alpha_sum_safe = torch.where(has_active.unsqueeze(-1), alpha_sum, torch.ones_like(alpha_sum))
    log_beta_normalizer = torch.lgamma(alpha_sum_safe) - (torch.lgamma(alpha) * maskf).sum(dim=-1)
    log_dirichlet_per_k = log_beta_normalizer + ((alpha - 1.0) * log_r).sum(dim=-1)  # [B,K]
    log_omega = torch.log(torch.clamp(omega, min=eps))
    log_mix = torch.logsumexp(log_omega + log_dirichlet_per_k, dim=-1)  # [B]
    return torch.where(has_active, log_mix, torch.zeros_like(log_mix))
