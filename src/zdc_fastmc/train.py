from __future__ import annotations
import argparse
from pathlib import Path
import json
import torch
from torch.utils.data import DataLoader
from .data import NPZShowerDataset
from .model import ZDCFastMC
from .losses import weighted_hit_bce, mixture_dirichlet_nll, compose_loss, kl_warmup_beta


def teacher_forcing_schedule(epoch: int, total_epochs: int, initial_prob: float = 1.0,
                             final_prob: float = 0.5, decay_start_frac: float = 0.1,
                             decay_end_frac: float = 0.3) -> float:
    """Fraction-of-training-based version of one_shot_prompt.md's curriculum (epochs
    1-10 / 11-30 / remaining out of a 100-epoch reference run), so short pilot runs
    still exercise scheduled sampling instead of only ever using it at full
    production epoch counts."""
    start_epoch = decay_start_frac * total_epochs
    end_epoch = decay_end_frac * total_epochs
    if epoch <= start_epoch:
        return initial_prob
    if epoch >= end_epoch:
        return final_prob
    frac = (epoch - start_epoch) / max(end_epoch - start_epoch, 1e-6)
    return initial_prob + frac * (final_prob - initial_prob)


def compute_training_loss(model: ZDCFastMC, batch: dict[str, torch.Tensor],
                          step: int = 0, total_steps: int = 1, kl_warmup_fraction: float = 0.2,
                          true_context_prob: float = 1.0):
    p4, ecal, hcal = batch['p4'], batch['ecal'], batch['hcal']
    outputs = model.teacher_forced(p4, ecal, hcal, true_context_prob=true_context_prob)
    profile_nll = -outputs.profile_log_prob.mean()
    mask = model.geometry.hcal_mask.to(hcal.device).unsqueeze(0)
    ecal_hit = ecal > 1e-6
    hcal_hit = hcal > 1e-6
    hit_loss = 0.25 * weighted_hit_bce(outputs.ecal_hit_logits, ecal_hit)
    hit_loss = hit_loss + 0.75 * weighted_hit_bce(outputs.hcal_hit_logits, hcal_hit, mask)
    energy_loss = 0.25 * mixture_dirichlet_nll(
        outputs.ecal_alpha_raw, outputs.ecal_omega_logits, ecal, ecal_hit
    )
    energy_loss = energy_loss + 0.75 * mixture_dirichlet_nll(
        outputs.hcal_alpha_raw, outputs.hcal_omega_logits, hcal, hcal_hit & mask
    )
    # Mean over ECAL + 64 HCAL layers, per losses.py section 19.5 of plan.md.
    kl = outputs.kl_per_layer.mean(dim=-1).mean()
    beta_kl = kl_warmup_beta(step, total_steps, kl_warmup_fraction)
    # Observable closure is evaluated on sampled rollouts. It is intentionally
    # zero in the likelihood training step to avoid using hard Bernoulli samples
    # as a noisy differentiable surrogate.
    observable = profile_nll * 0
    return compose_loss(profile_nll, hit_loss, energy_loss, kl, observable, beta_kl=beta_kl)


def train_step(model, batch, optimizer, gradient_clip=1.0, step: int = 0, total_steps: int = 1,
               kl_warmup_fraction: float = 0.2, true_context_prob: float = 1.0):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = compute_training_loss(model, batch, step, total_steps, kl_warmup_fraction, true_context_prob)
    loss.total.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError(
            f"non-finite gradient norm ({float(grad_norm)}) at step {step}; "
            "optimizer.step() skipped to avoid corrupting all weights via clip_grad_norm_'s "
            "shared scale factor. Loss components this step: "
            + ", ".join(f"{name}={float(getattr(loss, name).detach()):.4g}" for name in loss.__dataclass_fields__)
        )
    optimizer.step()
    metrics = {name: float(getattr(loss, name).detach()) for name in loss.__dataclass_fields__}
    metrics["grad_norm"] = float(grad_norm)
    return metrics


def run_training(args):
    device = torch.device(args.device)
    dataset = NPZShowerDataset(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == 'cuda')
    model = ZDCFastMC().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    history = []
    total_steps = max(1, args.epochs * len(loader))
    step = 0
    for epoch in range(args.epochs):
        running = []
        true_context_prob = teacher_forcing_schedule(epoch, args.epochs)
        for raw in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
            running.append(train_step(model, batch, optimizer, step=step, total_steps=total_steps,
                                      kl_warmup_fraction=args.kl_warmup_fraction,
                                      true_context_prob=true_context_prob))
            step += 1
        summary = {k: sum(x[k] for x in running) / len(running) for k in running[0]}
        summary['epoch'] = epoch
        history.append(summary)
        print(json.dumps(summary))
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'metrics': summary}, out/'last.pt')
    (out/'history.json').write_text(json.dumps(history, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='Canonical NPZ with p4, ecal, hcal arrays')
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--kl-warmup-fraction', type=float, default=0.2)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run_training(p.parse_args())

if __name__ == '__main__':
    main()
