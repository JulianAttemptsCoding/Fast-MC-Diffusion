import torch
from zdc_fastmc.contracts import ShowerBatch,default_hcal_mask

def test_contract():
    s=ShowerBatch(torch.zeros(2,400),torch.zeros(2,64,100),default_hcal_mask()); s.validate()
    assert s.total_gev.shape==(2,)
