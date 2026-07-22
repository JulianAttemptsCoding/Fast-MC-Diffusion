import torch
from zdc_fastmc.mixture_dirichlet import sample_mixture_dirichlet, mixture_dirichlet_log_prob, alpha_from_logits


def test_sample_sums_to_one_over_active_and_zero_outside():
    torch.manual_seed(0)
    b, k, n = 8, 3, 20
    omega = torch.softmax(torch.randn(b, k), dim=-1)
    alpha = alpha_from_logits(torch.randn(b, k, n))
    mask = torch.rand(b, n) > 0.5
    mask[:, 0] = True  # guarantee at least one active cell
    r = sample_mixture_dirichlet(omega, alpha, mask)
    assert torch.allclose(r.sum(-1), torch.ones(b), atol=1e-4)
    assert torch.all(r[~mask] == 0)
    assert (r >= 0).all()


def test_no_active_cells_gives_zero_vector():
    b, k, n = 2, 2, 5
    omega = torch.softmax(torch.randn(b, k), dim=-1)
    alpha = alpha_from_logits(torch.randn(b, k, n))
    mask = torch.zeros(b, n, dtype=torch.bool)
    r = sample_mixture_dirichlet(omega, alpha, mask)
    assert torch.all(r == 0)


def test_log_prob_finite_and_matches_single_component_dirichlet():
    torch.manual_seed(1)
    b, n = 4, 6
    mask = torch.ones(b, n, dtype=torch.bool)
    alpha_raw = torch.rand(b, 1, n) * 2 + 1.0
    omega = torch.ones(b, 1)  # single component -> exact Dirichlet
    r = torch.softmax(torch.randn(b, n), dim=-1)  # valid simplex point
    lp = mixture_dirichlet_log_prob(omega, alpha_raw, r, mask)
    ref = torch.distributions.Dirichlet(alpha_raw.squeeze(1)).log_prob(r)
    assert torch.isfinite(lp).all()
    assert torch.allclose(lp, ref, atol=1e-3)


def test_log_prob_gradient_finite_when_some_rows_have_no_active_cells():
    """Regression test: lgamma(alpha_sum=0) is +inf for an all-inactive row; even
    though torch.where discards that row's forward value, autograd still backprops
    through the discarded branch and must not poison other rows' gradients."""
    b, k, n = 5, 3, 8
    mask = torch.ones(b, n, dtype=torch.bool)
    mask[0] = False  # first row: no active cells at all
    mask[1, 1:] = False  # second row: exactly one active cell
    omega_logits = torch.randn(b, k, requires_grad=True)
    alpha_raw = torch.randn(b, k, n, requires_grad=True)
    omega = torch.softmax(omega_logits, dim=-1)
    alpha = alpha_from_logits(alpha_raw)
    r = torch.zeros(b, n)
    r[2:] = torch.softmax(torch.randn(b - 2, n), dim=-1)
    r[1, 0] = 1.0
    lp = mixture_dirichlet_log_prob(omega, alpha, r, mask)
    assert torch.isfinite(lp).all()
    assert lp[0] == 0  # no-active-cell row contributes exactly zero
    (-lp[2:].mean()).backward()
    assert torch.isfinite(omega_logits.grad).all()
    assert torch.isfinite(alpha_raw.grad).all()


def test_log_prob_gradient_flows():
    b, k, n = 3, 3, 10
    mask = torch.rand(b, n) > 0.3
    mask[:, 0] = True
    omega_logits = torch.randn(b, k, requires_grad=True)
    alpha_raw = torch.randn(b, k, n, requires_grad=True)
    r = sample_mixture_dirichlet(torch.softmax(omega_logits.detach(), -1), alpha_from_logits(alpha_raw.detach()), mask)
    omega = torch.softmax(omega_logits, dim=-1)
    alpha = alpha_from_logits(alpha_raw)
    lp = mixture_dirichlet_log_prob(omega, alpha, r, mask)
    (-lp.mean()).backward()
    assert omega_logits.grad is not None and torch.isfinite(omega_logits.grad).all()
    assert alpha_raw.grad is not None and torch.isfinite(alpha_raw.grad).all()
