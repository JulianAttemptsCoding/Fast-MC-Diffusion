import torch
from zdc_fastmc.model import ZDCFastMC
from zdc_fastmc.physics import NEUTRON_MASS_GEV
from zdc_fastmc.train import compute_training_loss, teacher_forcing_schedule


def test_full_ecal_hcal_loss_has_gradients():
    n = 2
    e = torch.tensor([50., 100.])
    p = torch.sqrt(e * e - NEUTRON_MASS_GEV ** 2)
    p4 = torch.stack([e, torch.zeros(n), torch.zeros(n), p], 1)
    ecal = torch.rand(n, 400) * .01
    hcal = torch.rand(n, 64, 100) * .001
    hcal[:, -1, 90:] = 0
    model = ZDCFastMC(hcal_width=16, message_blocks=1)
    loss = compute_training_loss(model, {'p4': p4, 'ecal': ecal, 'hcal': hcal})
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert model.hcal.hit.weight.grad is not None
    assert model.ecal.hit.weight.grad is not None


def test_teacher_forcing_schedule_matches_plan_shape():
    # 100-epoch reference: flat 1.0 through epoch 10, linear decay to 0.5 by epoch 30, flat after
    assert teacher_forcing_schedule(0, 100) == 1.0
    assert teacher_forcing_schedule(10, 100) == 1.0
    assert teacher_forcing_schedule(30, 100) == 0.5
    assert teacher_forcing_schedule(99, 100) == 0.5
    mid = teacher_forcing_schedule(20, 100)
    assert 0.5 < mid < 1.0


def test_teacher_forcing_schedule_scales_with_short_runs():
    # a 20-epoch pilot should still traverse the full curriculum, not stay at 1.0 throughout
    probs = [teacher_forcing_schedule(e, 20) for e in range(20)]
    assert probs[0] == 1.0
    assert probs[-1] == 0.5
    assert probs == sorted(probs, reverse=True)  # monotonically non-increasing
