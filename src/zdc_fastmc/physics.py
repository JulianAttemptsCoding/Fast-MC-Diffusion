from __future__ import annotations
import torch
NEUTRON_MASS_GEV = 0.9395654205

def derive_kinematics(p4: torch.Tensor, eps: float=1e-12) -> torch.Tensor:
    """Return [E,px,py,pz,p,kinetic,theta,phi,dx_dz,dy_dz,m2_residual]."""
    if p4.ndim != 2 or p4.shape[-1] != 4:
        raise ValueError("p4 must be [B,4] ordered [E,px,py,pz]")
    e, px, py, pz = p4.unbind(-1)
    p = torch.sqrt(torch.clamp(px*px+py*py+pz*pz, min=eps))
    theta = torch.atan2(torch.sqrt(px*px+py*py), pz)
    phi = torch.atan2(py, px)
    dz = torch.where(pz.abs()>eps, pz, torch.full_like(pz, eps))
    kinetic = e - NEUTRON_MASS_GEV
    residual = e*e-p*p-NEUTRON_MASS_GEV**2
    return torch.stack([e,px,py,pz,p,kinetic,theta,phi,px/dz,py/dz,residual], dim=-1)

def mass_shell_relative_error(p4: torch.Tensor) -> torch.Tensor:
    x=derive_kinematics(p4)
    return x[:,-1].abs()/(NEUTRON_MASS_GEV**2 + p4[:,0].square())
