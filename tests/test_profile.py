import torch
from zdc_fastmc.profile_flow import fractions_to_alr, alr_to_fractions, ConditionalProfile, ALR_EPS


def test_alr_roundtrip_and_profile():
    f = torch.softmax(torch.randn(5, 65), -1)
    f = torch.clamp(f, min=ALR_EPS); f = f / f.sum(-1, keepdim=True)  # bound away from the clamp the transform itself applies
    assert torch.allclose(alr_to_fractions(fractions_to_alr(f)), f, atol=1e-4)
    m = ConditionalProfile(cond_dim=8)
    c = torch.randn(5, 8)
    total = torch.rand(5) + 1
    lp = m.log_prob(total, f, c)
    assert lp.shape == (5,) and torch.isfinite(lp).all()


def test_alr_stable_when_last_component_is_exactly_zero():
    """Real showers routinely deposit exactly zero energy in the last HCAL layer
    (the deep leakage tail) -- the reference component must not be that one, and the
    transform must stay in a numerically sane range regardless."""
    f = torch.softmax(torch.randn(8, 65), -1)
    f = f.clone(); f[:, -1] = 0.0
    f = f / f.sum(-1, keepdim=True)
    alr = fractions_to_alr(f)
    assert torch.isfinite(alr).all()
    assert alr.abs().max() < 10.0  # eps=1e-3 bounds |log ratio| to ~6.9, not ~18.4 as eps=1e-8 would
    recovered = alr_to_fractions(alr)
    assert torch.allclose(recovered.sum(-1), torch.ones(8), atol=1e-5)
