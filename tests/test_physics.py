import torch
from zdc_fastmc.physics import derive_kinematics,mass_shell_relative_error,NEUTRON_MASS_GEV

def test_mass_shell():
    p=torch.tensor([[100.0,0.,0.,(100.0**2-NEUTRON_MASS_GEV**2)**0.5]])
    assert mass_shell_relative_error(p).item()<1e-6
    x=derive_kinematics(p); assert x.shape==(1,11)
