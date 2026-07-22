"""Gate C: train and evaluate B0 (conditional histogram) and B1 (independent hurdle
MLP) baselines before the proposed model. Establishes the minimum credible
fidelity/speed reference the primary model must beat (plan.md 12.1).
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from zdc_fastmc.geometry import load_saved_geometry
from zdc_fastmc.baselines import fit_b0_template, B0ConditionalHistogram, B1IndependentHurdleMLP
from zdc_fastmc.losses import weighted_hit_bce, mixture_dirichlet_nll
from zdc_fastmc.evaluate import compare_1d, classifier_two_sample_auc, high_level_features, save_report
from zdc_fastmc.shard_dataset import load_split_datasets, stage_shards_from_gcs


def _fetch(path: str, local: str) -> str:
    if path.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        fs.get(path, local)
        return local
    return path


def load_split_from_shards(shards_prefix: str, split_manifest: str, max_shards: int,
                           n_train: int, n_val: int, seed: int = 0):
    shard_paths = stage_shards_from_gcs(shards_prefix, "/tmp/gatec_shards", max_shards)
    split_manifest_local = _fetch(split_manifest, "/tmp/gatec_split_manifest.parquet")
    train_ds, val_ds = load_split_datasets(
        shard_paths, split_manifest_local, [("train", True), ("validation", False)]
    )

    rng = np.random.default_rng(seed)
    if 0 < n_train < len(train_ds):
        idx = rng.choice(len(train_ds), n_train, replace=False)
        train_p4, train_ecal, train_hcal = train_ds.p4[idx], train_ds.ecal[idx], train_ds.hcal[idx]
    else:
        train_p4, train_ecal, train_hcal = train_ds.p4, train_ds.ecal, train_ds.hcal
    if 0 < n_val < len(val_ds):
        val_p4, val_ecal, val_hcal = val_ds.p4[:n_val], val_ds.ecal[:n_val], val_ds.hcal[:n_val]
    else:
        val_p4, val_ecal, val_hcal = val_ds.p4, val_ds.ecal, val_ds.hcal

    to_t = lambda x: torch.from_numpy(x.astype(np.float32))  # noqa: E731
    print(f"[train_baselines] {len(train_ds)} train-pool events available, using {len(train_p4)}; "
         f"{len(val_ds)} val events available, using {len(val_p4)}", flush=True)
    return (to_t(train_p4), to_t(train_ecal), to_t(train_hcal)), (to_t(val_p4), to_t(val_ecal), to_t(val_hcal))


def train_b1(model: B1IndependentHurdleMLP, train_data, steps: int, batch_size: int, lr: float) -> list[dict]:
    p4, ecal, hcal = train_data
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    mask = model.geometry.hcal_mask.unsqueeze(0)
    history = []
    n = len(p4)
    for step in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),))
        bp4, becal, bhcal = p4[idx], ecal[idx], hcal[idx]
        c = model.condition(bp4)
        total = becal.sum(-1) + bhcal.sum((-1, -2))
        layers = torch.cat([becal.sum(-1, keepdim=True), bhcal.sum(-1)], dim=-1)
        fractions = layers / torch.clamp(total.unsqueeze(-1), min=1e-12)
        profile_nll = -model.profile.log_prob(total, fractions, c).mean()

        ecal_xy = model.geometry.ecal_xy_cm.unsqueeze(0).expand(len(bp4), -1, -1)
        elogits, ealpha, eomega = model.ecal_head(c, ecal_xy)
        ehit = becal > 1e-6
        hit_loss = 0.25 * weighted_hit_bce(elogits, ehit)
        energy_loss = 0.25 * mixture_dirichlet_nll(ealpha, eomega, becal, ehit)

        hloss_hit = torch.zeros(())
        hloss_energy = torch.zeros(())
        for layer in torch.randperm(64)[:8]:  # subsample layers per step to keep CPU dev iteration tractable
            xy = model.geometry.hcal_xy_cm[layer].unsqueeze(0).expand(len(bp4), -1, -1)
            li = torch.full((len(bp4),), int(layer), dtype=torch.long)
            hlogits, halpha, homega = model.hcal_head(c, xy, li)
            hhit = (bhcal[:, layer] > 1e-6) & mask[0, layer].unsqueeze(0)
            hloss_hit = hloss_hit + weighted_hit_bce(hlogits, hhit, mask[:, layer])
            hloss_energy = hloss_energy + mixture_dirichlet_nll(halpha, homega, bhcal[:, layer], hhit)
        hit_loss = hit_loss + 0.75 * hloss_hit / 8
        energy_loss = energy_loss + 0.75 * hloss_energy / 8

        total_loss = profile_nll + hit_loss + energy_loss
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite B1 gradient at step {step}")
        optimizer.step()
        history.append({"step": step, "profile_nll": profile_nll.item(), "hit_loss": hit_loss.item(),
                        "energy_loss": energy_loss.item(), "total": total_loss.item()})
    return history


def evaluate_model(name: str, sample_fn, val_data, n_eval: int) -> dict:
    p4, ecal, hcal = val_data
    n_eval = min(n_eval, len(p4))
    ref_ecal, ref_hcal = ecal[:n_eval].numpy(), hcal[:n_eval].numpy()
    gen_ecal, gen_hcal = [], []
    t0 = time.time()
    for i in range(n_eval):
        shower = sample_fn(p4[i:i + 1], seed=1000 + i)
        gen_ecal.append(shower.ecal_gev.numpy()[0])
        gen_hcal.append(shower.hcal_gev.numpy()[0])
    elapsed = time.time() - t0
    gen_ecal = np.stack(gen_ecal); gen_hcal = np.stack(gen_hcal)

    ref_total = ref_ecal.sum(1) + ref_hcal.sum((1, 2))
    gen_total = gen_ecal.sum(1) + gen_hcal.sum((1, 2))
    total_cmp = compare_1d(ref_total, gen_total)

    ref_feat = high_level_features(ref_ecal, ref_hcal)
    gen_feat = high_level_features(gen_ecal, gen_hcal)
    auc = classifier_two_sample_auc(ref_feat, gen_feat)

    return {
        "model": name, "n_eval": n_eval, "latency_s_per_event": elapsed / max(n_eval, 1),
        "total_energy_comparison": {
            "relative_mean_bias": total_cmp.relative_mean_bias, "wasserstein1": total_cmp.wasserstein1,
            "ks": total_cmp.ks, "js": total_cmp.js,
        },
        "high_level_classifier_auc": auc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-gcs-prefix", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--b1-steps", type=int, default=100)
    ap.add_argument("--out", default="artifacts/audit/gatec_baselines.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    geometry_local = _fetch(args.geometry, "/tmp/gatec_geometry.npz")
    geometry = load_saved_geometry(geometry_local)
    train_data, val_data = load_split_from_shards(
        args.shards_gcs_prefix, args.split_manifest, args.max_shards, args.n_train, args.n_val, args.seed
    )

    print("fitting B0...", flush=True)
    template = fit_b0_template(train_data[0], train_data[1], train_data[2], geometry.hcal_mask)
    b0 = B0ConditionalHistogram(template, geometry.hcal_mask)
    b0_metrics = evaluate_model("B0_conditional_histogram", b0.sample, val_data, args.n_eval)
    print(json.dumps(b0_metrics, indent=2), flush=True)

    print("training B1...", flush=True)
    torch.manual_seed(0)
    b1 = B1IndependentHurdleMLP(geometry)
    b1_history = train_b1(b1, train_data, args.b1_steps, batch_size=64, lr=3e-4)
    b1.eval()
    b1_metrics = evaluate_model("B1_independent_hurdle_mlp", b1.sample, val_data, args.n_eval)
    b1_metrics["train_loss_first_vs_last"] = [b1_history[0]["total"], b1_history[-1]["total"]]
    print(json.dumps(b1_metrics, indent=2), flush=True)

    report = {"B0": b0_metrics, "B1": b1_metrics, "b1_training_history": b1_history}
    if args.out.startswith("gs://"):
        local_out = "/tmp/gatec_baselines.json"
        save_report(local_out, report)
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        fs.put(local_out, args.out)
    else:
        save_report(args.out, report)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
