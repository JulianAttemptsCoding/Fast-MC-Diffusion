from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch

ECAL_CELLS = 400
HCAL_LAYERS = 64
HCAL_PADDED_CELLS = 100
HCAL_VALID_CELLS = 6390
TOTAL_VALID_CELLS = ECAL_CELLS + HCAL_VALID_CELLS


def default_hcal_mask(device: torch.device | None = None) -> torch.Tensor:
    mask = torch.ones(HCAL_LAYERS, HCAL_PADDED_CELLS, dtype=torch.bool, device=device)
    mask[-1, 90:] = False
    return mask

@dataclass(frozen=True)
class EventCondition:
    p4_gev: torch.Tensor
    vertex_cm: Optional[torch.Tensor] = None
    def validate(self) -> None:
        if self.p4_gev.ndim != 2 or self.p4_gev.shape[-1] != 4:
            raise ValueError(f"p4_gev must have shape [B,4], got {tuple(self.p4_gev.shape)}")
        if not torch.isfinite(self.p4_gev).all():
            raise ValueError("p4_gev contains NaN/Inf")
        if self.vertex_cm is not None:
            if self.vertex_cm.shape != (self.p4_gev.shape[0], 3):
                raise ValueError("vertex_cm must have shape [B,3]")
            if not torch.isfinite(self.vertex_cm).all():
                raise ValueError("vertex_cm contains NaN/Inf")

@dataclass
class ShowerBatch:
    ecal_gev: torch.Tensor
    hcal_gev: torch.Tensor
    hcal_mask: torch.Tensor
    def validate(self) -> None:
        if self.ecal_gev.ndim != 2 or self.ecal_gev.shape[-1] != ECAL_CELLS:
            raise ValueError("ecal_gev must have shape [B,400]")
        if self.hcal_gev.ndim != 3 or self.hcal_gev.shape[1:] != (64,100):
            raise ValueError("hcal_gev must have shape [B,64,100]")
        if self.hcal_mask.shape != (64,100) or self.hcal_mask.dtype != torch.bool:
            raise ValueError("hcal_mask must be bool [64,100]")
        if (self.ecal_gev < 0).any() or (self.hcal_gev < 0).any():
            raise ValueError("energies must be nonnegative")
        if not torch.isfinite(self.ecal_gev).all() or not torch.isfinite(self.hcal_gev).all():
            raise ValueError("energies contain NaN/Inf")
        invalid = ~self.hcal_mask.unsqueeze(0)
        if not torch.equal(self.hcal_gev.masked_select(invalid), torch.zeros_like(self.hcal_gev.masked_select(invalid))):
            raise ValueError("invalid HCAL padding must be exactly zero")
    @property
    def total_gev(self) -> torch.Tensor:
        return self.ecal_gev.sum(-1) + self.hcal_gev.sum((-1,-2))
