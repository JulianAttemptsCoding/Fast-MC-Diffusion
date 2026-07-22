from __future__ import annotations
import torch
from .model import ZDCFastMC

def sample_showers(p4_gev:torch.Tensor,n_samples=1,seed=123,checkpoint=None):
    model=ZDCFastMC()
    if checkpoint is not None: model.load_state_dict(torch.load(checkpoint,map_location='cpu'))
    model.eval(); return model.sample(p4_gev,n_samples=n_samples,seed=seed)
