from __future__ import annotations
import torch
from torch import nn
from torch.distributions import Normal


ALR_EPS = 1e-3


def fractions_to_alr(fractions: torch.Tensor, eps: float = ALR_EPS) -> torch.Tensor:
    """Additive-log-ratio transform using the FIRST component (ECAL) as reference.

    Input is a simplex vector [..., K]; output is unconstrained [..., K-1]. The
    reference component must be the one least likely to be exactly zero, since the
    log-ratio blows up otherwise: real showers routinely deposit exactly zero energy
    in the last HCAL layer (deep leakage tail is frequently empty) but essentially
    never in the ECAL, so ECAL (component 0 of the 65-vector) is the reference, not
    the last component. eps=1e-3 (not 1e-8): with a real, sometimes-exactly-zero
    layer clamped to eps, the worst-case |log ratio| is log(1/eps); 1e-8 gives ~18.4,
    large enough that a random-init Normal likelihood produces a finite-but-huge NLL
    whose *gradient* overflows to NaN/Inf during backward (observed empirically on
    real data -- the synthetic smoke test never has exact zeros, so it never surfaced
    this). eps=1e-3 caps the worst case at ~6.9, well inside a stable range, and any
    true fraction below 1e-3 of a layer's already-tiny total is physically negligible.
    """
    f = torch.clamp(fractions, min=eps)
    f = f / f.sum(dim=-1, keepdim=True)
    return torch.log(f[..., 1:]) - torch.log(f[..., :1])


def alr_to_fractions(alr: torch.Tensor) -> torch.Tensor:
    logits = torch.cat([torch.zeros_like(alr[..., :1]), alr], dim=-1)
    return torch.softmax(logits, dim=-1)


class ConditionalProfile(nn.Module):
    """Conditional diagonal logistic-normal profile model.

    Models log(total visible energy) and the ALR coordinates of the 65-component
    ECAL+HCAL longitudinal budget. The ALR representation is identifiable and
    respects the simplex exactly on sampling.
    """
    def __init__(self, cond_dim: int = 128, hidden: int = 256, n_budgets: int = 65):
        super().__init__()
        self.n_budgets = n_budgets
        output_dim = 1 + (n_budgets - 1)
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * output_dim),
        )

    MIN_SCALE = 0.1

    def _params(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, raw_scale = self.net(c).chunk(2, dim=-1)
        # A 1e-4 floor lets `scale` collapse near zero for some (event, dimension) at
        # random init; combined with an unconverged `mu`, (y-mu)/scale can reach the
        # thousands, producing a finite-but-huge NLL whose *gradient* overflows to
        # NaN (observed empirically -- profile_nll ~3e6, gradient norm NaN, on real
        # training data at step 0). 0.1 keeps the worst-case z-score bounded to the
        # low hundreds even under a poorly-initialized network, which is stable; the
        # network can still learn a confident (low-scale) fit above this floor once
        # mu has converged.
        return mu, torch.nn.functional.softplus(raw_scale) + self.MIN_SCALE

    def log_prob(self, total: torch.Tensor, fractions: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        mu, scale = self._params(c)
        y = torch.cat([
            torch.log(torch.clamp(total, min=1e-8)).unsqueeze(-1),
            fractions_to_alr(fractions),
        ], dim=-1)
        # The omitted ALR Jacobian depends only on the target and therefore does
        # not change maximum-likelihood parameter estimates. Include it when an
        # absolute normalized density is required.
        return Normal(mu, scale).log_prob(y).sum(dim=-1)

    def sample(self, c: torch.Tensor, generator: torch.Generator | None = None):
        mu, scale = self._params(c)
        eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
        y = mu + scale * eps
        total = torch.exp(y[:, 0])
        fractions = alr_to_fractions(y[:, 1:])
        return total, fractions, total.unsqueeze(-1) * fractions
