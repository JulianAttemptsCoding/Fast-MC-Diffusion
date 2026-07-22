from __future__ import annotations
from dataclasses import dataclass
import torch

@dataclass
class RobustScaler:
    median: torch.Tensor
    scale: torch.Tensor
    @classmethod
    def fit(cls, x: torch.Tensor, eps: float=1e-6) -> "RobustScaler":
        med=x.median(dim=0).values
        q1=torch.quantile(x,0.25,dim=0); q3=torch.quantile(x,0.75,dim=0)
        return cls(med, torch.clamp(q3-q1,min=eps))
    def transform(self,x:torch.Tensor)->torch.Tensor: return (x-self.median)/self.scale
    def inverse(self,x:torch.Tensor)->torch.Tensor: return x*self.scale+self.median

def energy_to_hit_fraction(e: torch.Tensor, budget: torch.Tensor, threshold: float=1e-6):
    hit=e>threshold
    frac=e/torch.clamp(budget.unsqueeze(-1),min=1e-12)
    frac=torch.where(hit, frac, torch.zeros_like(frac))
    return hit,frac
