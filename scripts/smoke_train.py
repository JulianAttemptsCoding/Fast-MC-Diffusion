import torch
from zdc_fastmc.model import ZDCFastMC
from zdc_fastmc.physics import NEUTRON_MASS_GEV
from zdc_fastmc.train import train_step

n = 2
e = torch.linspace(50, 250, n)
p = torch.sqrt(e * e - NEUTRON_MASS_GEV ** 2)
p4 = torch.stack([e, torch.zeros(n), torch.zeros(n), p], 1)
batch = {'p4': p4, 'ecal': torch.rand(n, 400) * .01, 'hcal': torch.rand(n, 64, 100) * .001}
batch['hcal'][:, -1, 90:] = 0
model = ZDCFastMC(hcal_width=16, message_blocks=1)
optimizer = torch.optim.AdamW(model.parameters(), 1e-4)
print(train_step(model, batch, optimizer))
