import torch
from zdc_fastmc.geometry import synthetic_geometry
from zdc_fastmc.baselines import fit_b0_template, B0ConditionalHistogram, B1IndependentHurdleMLP
from zdc_fastmc.physics import NEUTRON_MASS_GEV


def _fake_batch(n=64):
    torch.manual_seed(0)
    e = torch.rand(n) * 200 + 50
    p = torch.sqrt(e * e - NEUTRON_MASS_GEV ** 2)
    p4 = torch.stack([e, torch.zeros(n), torch.zeros(n), p], 1)
    scale = (e / 100.0).view(n, 1, 1)  # genuine energy dependence, so the regression has real signal
    ecal = torch.rand(n, 400) * 0.01 * scale.squeeze(-1)
    hcal = torch.rand(n, 64, 100) * 0.001 * scale
    hcal[:, -1, 90:] = 0
    return p4, ecal, hcal


def test_b0_conditions_on_energy():
    geom = synthetic_geometry()
    p4, ecal, hcal = _fake_batch()
    template = fit_b0_template(p4, ecal, hcal, geom.hcal_mask)
    b0 = B0ConditionalHistogram(template, geom.hcal_mask)
    low = torch.tensor([[51.0, 0.0, 0.0, (51.0 ** 2 - NEUTRON_MASS_GEV ** 2) ** 0.5]])
    high = torch.tensor([[249.0, 0.0, 0.0, (249.0 ** 2 - NEUTRON_MASS_GEV ** 2) ** 0.5]])
    shower_low = b0.sample(low, seed=1)
    shower_high = b0.sample(high, seed=1)
    shower_low.validate(); shower_high.validate()
    # a genuinely conditional B0 must predict a higher mean response for higher energy
    assert shower_high.total_gev.item() > shower_low.total_gev.item()


def test_b1_sample_contract_and_stochasticity():
    geom = synthetic_geometry()
    b1 = B1IndependentHurdleMLP(geom)
    p4 = torch.tensor([[100.0, 0.0, 0.0, (100.0 ** 2 - NEUTRON_MASS_GEV ** 2) ** 0.5]])
    a = b1.sample(p4, seed=1)
    b = b1.sample(p4, seed=2)
    a.validate(); b.validate()
    assert not torch.equal(a.hcal_gev, b.hcal_gev)
