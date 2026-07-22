from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .mixture_dirichlet import alpha_from_logits, sample_mixture_dirichlet

N_DIRICHLET_COMPONENTS = 3
# See ecal_generator.py / profile_flow.py MIN_SCALE for why this floor is 0.1, not
# the more permissive 1e-4 a naive softplus+eps parameterization would use.
MIN_LATENT_SIGMA = 0.1


class EdgeConditionedMessageBlock(nn.Module):
    """Message passing using precomputed static edge features (dx, dy, distance) over
    a fixed-width *neighbor list*, not a dense N x N adjacency matrix -- the geometry
    is genuinely sparse (interior hex nodes have exactly 6 neighbors), and materializing
    an O(N^2) edge tensor per layer, retained across all 64 unrolled layers for
    backprop, is not just wasteful but scales to tens of GB and crashes at realistic
    batch sizes (observed empirically: an all-64-layer backward pass at batch 32 on a
    100-node graph exhausted memory and segfaulted). Gathering only the true ~6
    neighbors per node cuts the edge tensor by ~16x and removes the scaling problem
    entirely."""
    def __init__(self, node_width: int, edge_width: int = 64):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(2 * node_width + edge_width, edge_width), nn.SiLU())
        self.msg_proj = nn.Linear(edge_width, node_width)
        self.update = nn.Linear(2 * node_width, node_width)
        self.norm = nn.LayerNorm(node_width)

    def forward(self, h: torch.Tensor, edge_feat: torch.Tensor,
               neighbor_idx: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
        b, n, w = h.shape
        k = neighbor_idx.shape[-1]
        hi = h.unsqueeze(2).expand(b, n, k, w)
        hj = h[:, neighbor_idx]  # advanced indexing: [N,K] index -> [B,N,K,W], no O(N^2) intermediate
        edge_input = torch.cat([hi, hj, edge_feat.unsqueeze(0).expand(b, -1, -1, -1)], dim=-1)
        message = self.msg_proj(self.edge_mlp(edge_input))
        mask = neighbor_mask.unsqueeze(0).unsqueeze(-1).to(h.dtype)
        message = message * mask
        degree = torch.clamp(neighbor_mask.sum(dim=-1, keepdim=True).to(h.dtype), min=1).unsqueeze(0)
        aggregated = message.sum(dim=2) / degree
        return self.norm(h + F.silu(self.update(torch.cat([h, aggregated], dim=-1))))


class HCALGenerator(nn.Module):
    """Weight-shared recurrent graph generator for all 64 HCAL layers.

    Each current node receives the prior layer's energy at the same readout slot.
    Message passing is edge-conditioned on static geometry (dx, dy, distance) per
    plan.md 8.2-8.3, not plain binary adjacency.

    Carries a learned conditional latent prior p_psi(z_l|c_l) per layer and, for
    training only, a posterior q_phi(z_l|c_l, Y_l_true) that observes the true current
    layer. Sampling uses the prior; teacher-forced training uses a reparameterized draw
    from the posterior and reports KL(q||p) for the loss.

    Occupancy and positive-energy fraction (mixture-Dirichlet, K components) are
    separate heads sharing the same node representation, per plan.md 7.5-7.6.
    """
    def __init__(self, cond_dim=128, latent_dim=16, width=128, n_layers=64, message_blocks=4,
                edge_width=64, n_components: int = N_DIRICHLET_COMPONENTS):
        super().__init__()
        self.latent_dim = latent_dim
        self.width = width
        self.edge_width = edge_width
        self.n_components = n_components
        self.layer_emb = nn.Embedding(n_layers, 16)
        self.prev_energy_encoder = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16))
        self.init = nn.Linear(cond_dim + latent_dim + 16 + 2 + 16 + width, width)
        self.edge_encoder = nn.Sequential(nn.Linear(3, edge_width), nn.SiLU())
        self.blocks = nn.ModuleList([EdgeConditionedMessageBlock(width, edge_width) for _ in range(message_blocks)])
        self.hit = nn.Linear(width, 1)
        self.alpha_head = nn.Linear(width, n_components)
        self.omega_head = nn.Linear(width, n_components)
        self.gru = nn.GRUCell(width, width)

        layer_ctx_dim = cond_dim + 16 + width + 16
        self.prior_net = nn.Sequential(nn.Linear(layer_ctx_dim, 128), nn.SiLU(), nn.Linear(128, 2 * latent_dim))
        self.true_energy_encoder = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16))
        self.posterior_net = nn.Sequential(nn.Linear(layer_ctx_dim + 16, 128), nn.SiLU(), nn.Linear(128, 2 * latent_dim))

    def _layer_context(self, c: torch.Tensor, layer_idx: torch.Tensor,
                       prev_energy: torch.Tensor, prev_summary: torch.Tensor) -> torch.Tensor:
        layer = self.layer_emb(layer_idx)
        pe = self.prev_energy_encoder(torch.stack([torch.log1p(prev_energy), (prev_energy > 1e-6).to(prev_energy.dtype)], dim=-1))
        pe_pooled = pe.mean(dim=1)
        return torch.cat([c, layer, prev_summary, pe_pooled], dim=-1)

    def prior(self, c: torch.Tensor, layer_idx: torch.Tensor, prev_energy: torch.Tensor,
             prev_summary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = self._layer_context(c, layer_idx, prev_energy, prev_summary)
        mu, raw_sigma = self.prior_net(ctx).chunk(2, dim=-1)
        return mu, F.softplus(raw_sigma) + MIN_LATENT_SIGMA

    def posterior(self, c: torch.Tensor, layer_idx: torch.Tensor, prev_energy: torch.Tensor,
                 prev_summary: torch.Tensor, layer_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = self._layer_context(c, layer_idx, prev_energy, prev_summary)
        te = self.true_energy_encoder(torch.stack([torch.log1p(layer_true), (layer_true > 1e-6).to(layer_true.dtype)], dim=-1)).mean(dim=1)
        mu, raw_sigma = self.posterior_net(torch.cat([ctx, te], dim=-1)).chunk(2, dim=-1)
        return mu, F.softplus(raw_sigma) + MIN_LATENT_SIGMA

    def _edge_features(self, xy_unbatched: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
        """xy_unbatched: [N,2] (geometry is identical across the batch, so this takes
        the unbatched form), neighbor_idx: [N,K] -> [N,K,edge_width], from
        (dx,dy,distance) to each of the up-to-K true neighbors."""
        xy_j = xy_unbatched[neighbor_idx]  # [N,K,2]
        delta = xy_j - xy_unbatched.unsqueeze(1)  # [N,K,2]
        dist = delta.norm(dim=-1, keepdim=True)
        return self.edge_encoder(torch.cat([delta, dist], dim=-1))

    def forward_layer(self, c, z, layer_idx, xy, neighbor_idx, neighbor_mask, prev_energy, prev_summary, state):
        batch, nodes, _ = xy.shape
        layer = self.layer_emb(layer_idx).unsqueeze(1).expand(-1, nodes, -1)
        cc = c.unsqueeze(1).expand(-1, nodes, -1)
        zz = z.unsqueeze(1).expand(-1, nodes, -1)
        ps = prev_summary.unsqueeze(1).expand(-1, nodes, -1)
        pe = torch.stack([torch.log1p(prev_energy), (prev_energy > 1e-6).to(prev_energy.dtype)], dim=-1)
        pe = self.prev_energy_encoder(pe)
        h = self.init(torch.cat([cc, zz, layer, xy, pe, ps], dim=-1))
        edge_feat = self._edge_features(xy[0], neighbor_idx)
        for block in self.blocks:
            h = block(h, edge_feat, neighbor_idx, neighbor_mask)
        logits = self.hit(h).squeeze(-1)
        alpha_raw = self.alpha_head(h).transpose(1, 2)  # [B,K,N]
        pooled = h.mean(dim=1)
        omega_logits = self.omega_head(pooled)
        state = self.gru(pooled, state)
        return logits, alpha_raw, omega_logits, state, pooled

    def sample_layer(self, c, z, layer_idx, xy, neighbor_idx, neighbor_mask, mask, budget, prev_energy,
                     prev_summary, state, generator=None):
        logits, alpha_raw, omega_logits, state, pooled = self.forward_layer(
            c, z, layer_idx, xy, neighbor_idx, neighbor_mask, prev_energy, prev_summary, state
        )
        probs = torch.sigmoid(logits).masked_fill(~mask, 0)
        hit = (torch.rand(probs.shape, device=probs.device, generator=generator) < probs) & mask
        empty = (~hit.any(dim=-1)) & (budget > 0)
        if empty.any():
            masked_probs = probs.masked_fill(~mask, -1)
            hit[empty, torch.argmax(masked_probs[empty], dim=-1)] = True
        alpha = alpha_from_logits(alpha_raw)
        omega = torch.softmax(omega_logits, dim=-1)
        frac = sample_mixture_dirichlet(omega, alpha, hit, generator=generator)
        energy = (budget.unsqueeze(-1) * frac).masked_fill(~mask, 0)
        return energy, logits, alpha_raw, omega_logits, state, pooled
