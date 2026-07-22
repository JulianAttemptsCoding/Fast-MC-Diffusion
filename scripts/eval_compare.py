"""Independent fidelity comparison: current model checkpoint vs Gate C baselines vs
real events read fresh from the raw ROOT file (not the canonical NPZ shards -- this
catches any drift/bug specific to the shard-writing pipeline that a shard-vs-shard
comparison could never see). Only ever touches split=='validation' events; split=='test'
is never read, matching the locked-test-set discipline in one_shot_prompt.md.

Produces: an energy-binned fidelity report (bias, resolution, classifier AUC, shower-shape
observables, formal acceptance-gate pass/fail per plan.md thresholds) and a small sample
of representative real/generated per-event cell arrays for a 3D viewer.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from zdc_fastmc.geometry import load_saved_geometry
from zdc_fastmc.model import ZDCFastMC
from zdc_fastmc.data import iter_canonical_chunks
from zdc_fastmc.evaluate import (
    compare_1d, classifier_two_sample_auc, high_level_features, bootstrap_ci,
    conditional_energy_report, acceptance_gates, transverse_moments, shower_start_layer,
    occupancy_absolute_error, energy_resolution,
)


def _fetch(path: str, local: str) -> str:
    if path.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        fs.get(path, local)
        return local
    return path


def collect_validation_events(source: str, geometry, split_manifest_path: str, n_chunks: int,
                              chunk_size: int, total_events: int, cap: int, seed: int = 7):
    """Stream evenly-spaced chunks across the whole raw ROOT file (not one contiguous
    block -- production runs are often ordered by energy setting, so a single contiguous
    slice would badly under-cover the 0-300 GeV range) and keep only validation-split
    events, straight from source, never from the canonical shards."""
    manifest = pd.read_parquet(split_manifest_path).set_index("event_id")
    starts = np.linspace(0, max(total_events - chunk_size, 0), n_chunks).astype(int)
    p4s, ecals, hcals, eids = [], [], [], []
    for start in starts:
        for chunk in iter_canonical_chunks(source, geometry, chunk_size=chunk_size,
                                           entry_start=int(start), entry_stop=int(start) + chunk_size):
            known = np.isin(chunk.event_id, manifest.index.to_numpy())
            if not known.any():
                continue
            rows = manifest.reindex(chunk.event_id[known])
            is_val = (rows["split"] == "validation").to_numpy()
            sel_idx = np.where(known)[0][is_val]
            if len(sel_idx) == 0:
                continue
            p4s.append(chunk.p4_gev[sel_idx]); ecals.append(chunk.ecal_energy_gev[sel_idx])
            hcals.append(chunk.hcal_energy_gev[sel_idx]); eids.append(chunk.event_id[sel_idx])
        if sum(len(e) for e in eids) >= cap:
            break
    if not p4s:
        raise RuntimeError(
            f"collect_validation_events found zero validation-split events across {n_chunks} chunks "
            f"of {chunk_size} spanning entry 0..{total_events} -- increase --n-chunks/--chunk-size or "
            "check --split-manifest matches --raw-root's event_id range"
        )
    p4 = np.concatenate(p4s)[:cap]; ecal = np.concatenate(ecals)[:cap]
    hcal = np.concatenate(hcals)[:cap]; event_id = np.concatenate(eids)[:cap]
    # Hard assertion, not just a comment: this function must never admit a test-split event.
    test_rows = manifest.reindex(event_id)
    assert (test_rows["split"] != "test").all(), "collect_validation_events leaked a test-split event"
    return p4, ecal, hcal, event_id


def sample_matched(model: ZDCFastMC, p4: np.ndarray, seed: int = 999):
    model.eval()
    gen_ecal, gen_hcal = [], []
    p4_t = torch.from_numpy(p4.astype(np.float32))
    with torch.no_grad():
        for i in range(len(p4)):
            shower = model.sample(p4_t[i:i + 1], seed=seed + i)
            gen_ecal.append(shower.ecal_gev.numpy()[0])
            gen_hcal.append(shower.hcal_gev.numpy()[0])
    return np.stack(gen_ecal), np.stack(gen_hcal)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion -- more reliable than the normal
    (Wald) approximation at the small k/large-n, low-p regime the violation rate sits in
    (e.g. k=72, n=3000 -> p=0.024, where Wald's symmetric interval can dip below 0 or
    misstate the true coverage)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def reproducibility_test(model: ZDCFastMC, violating_p4: np.ndarray, control_p4: np.ndarray,
                         n_repeats: int, seed: int = 8000) -> dict:
    """Does a real event that produced one energy-conservation violation reliably
    reproduce it under different random seeds (a structural weak spot in conditioning
    space), or was that one draw just an unlucky sample that could have happened for any
    condition (pure stochastic runaway, independent of the input)? Resample each
    condition in both sets n_repeats times and compare the two conditional violation
    rates -- if they're statistically indistinguishable, the failure is condition-
    independent; if the violating set's rate is far higher, specific conditions are
    genuinely more dangerous and worth investigating directly (e.g. by energy or angle)."""
    def rate_for(p4_set, tag):
        n_violations, n_trials = 0, 0
        per_condition = []
        for i, row in enumerate(p4_set):
            e = float(row[0])
            hits = 0
            for r in range(n_repeats):
                shower = model.sample(torch.from_numpy(row[None].astype(np.float32)), seed=seed + i * 10000 + r)
                total = float(shower.ecal_gev.sum() + shower.hcal_gev.sum())
                if total > e * 1.01:
                    hits += 1
            n_violations += hits
            n_trials += n_repeats
            per_condition.append({"incident_energy_gev": e, "violations": hits, "trials": n_repeats})
        ci = wilson_ci(n_violations, n_trials)
        return {
            "n_conditions": len(p4_set), "n_repeats_per_condition": n_repeats,
            "n_violations": n_violations, "n_trials": n_trials,
            "violation_rate": n_violations / max(n_trials, 1), "wilson_ci_95": list(ci),
            "n_conditions_with_any_violation": sum(1 for c in per_condition if c["violations"] > 0),
            "per_condition": per_condition,
        }
    return {
        "violating_conditions": rate_for(violating_p4, "violating"),
        "control_conditions": rate_for(control_p4, "control"),
    }


def sample_repeated(model: ZDCFastMC, p4_single: np.ndarray, n_samples: int, seed: int = 5000):
    model.eval()
    p4_t = torch.from_numpy(np.tile(p4_single.astype(np.float32), (n_samples, 1)))
    gen_ecal, gen_hcal = [], []
    with torch.no_grad():
        for i in range(n_samples):
            shower = model.sample(p4_t[i:i + 1], seed=seed + i)
            gen_ecal.append(shower.ecal_gev.numpy()[0])
            gen_hcal.append(shower.hcal_gev.numpy()[0])
    return np.stack(gen_ecal), np.stack(gen_hcal)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gatec-baselines", default="")
    ap.add_argument("--free-running-history", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-chunks", type=int, default=24)
    ap.add_argument("--chunk-size", type=int, default=3000)
    ap.add_argument("--total-events-in-file", type=int, default=764940)
    ap.add_argument("--cap-real-events", type=int, default=3000)
    ap.add_argument("--explicit-energies-gev", default="20,50,80,120,160,200,240,280")
    ap.add_argument("--n-samples-per-condition", type=int, default=20)
    ap.add_argument("--hcal-width", type=int, default=128)
    ap.add_argument("--message-blocks", type=int, default=4)
    ap.add_argument("--cond-dim", type=int, default=128)
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    out_local = Path("/tmp/eval_compare"); out_local.mkdir(parents=True, exist_ok=True)

    geometry_local = _fetch(args.geometry, "/tmp/geometry.npz")
    geometry = load_saved_geometry(geometry_local)
    split_manifest_local = _fetch(args.split_manifest, "/tmp/split_manifest.parquet")

    model = ZDCFastMC(geometry=geometry, cond_dim=args.cond_dim, latent_dim=args.latent_dim,
                      hcal_width=args.hcal_width, message_blocks=args.message_blocks)
    ckpt_local = _fetch(args.checkpoint, "/tmp/eval_checkpoint.pt")
    checkpoint = torch.load(ckpt_local, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    print(f"[eval_compare] loaded checkpoint: epoch={checkpoint['epoch']}, step={checkpoint['step']}", flush=True)

    t0 = time.time()
    p4, ref_ecal, ref_hcal, event_id = collect_validation_events(
        args.raw_root, geometry, split_manifest_local, args.n_chunks, args.chunk_size,
        args.total_events_in_file, args.cap_real_events, seed=args.seed,
    )
    print(f"[eval_compare] collected {len(p4)} real validation events straight from raw ROOT in {time.time()-t0:.1f}s, "
         f"energy range [{p4[:,0].min():.1f}, {p4[:,0].max():.1f}] GeV", flush=True)

    t0 = time.time()
    gen_ecal, gen_hcal = sample_matched(model, p4, seed=args.seed + 1)
    print(f"[eval_compare] generated {len(p4)} matched samples in {time.time()-t0:.1f}s", flush=True)

    ref_total = ref_ecal.sum(1) + ref_hcal.sum((1, 2))
    gen_total = gen_ecal.sum(1) + gen_hcal.sum((1, 2))

    # A calorimeter can only absorb energy from the incident particle -- generated_total
    # must never exceed the conditioning p4 energy (a small tolerance covers float roundoff,
    # not real detector nonlinearity, since ZDC response here is far below full containment
    # anyway). Any violation is an unambiguous, physically-impossible failure of the
    # free-running (autoregressive) rollout -- not a soft statistical outlier -- and a
    # single such event can dominate a naive mean-based bias by orders of magnitude.
    violation = gen_total > (p4[:, 0] * 1.01)
    violation_rate = float(violation.mean())
    clean = ~violation

    overall = asdict(compare_1d(ref_total, gen_total))
    overall["reference_resolution"] = energy_resolution(ref_total)
    overall["generated_resolution"] = energy_resolution(gen_total)
    overall["bootstrap_ci_95"] = list(bootstrap_ci(ref_total, gen_total))
    overall["reference_median"] = float(np.median(ref_total))
    overall["generated_median"] = float(np.median(gen_total))
    overall["relative_median_bias"] = float((np.median(gen_total) - np.median(ref_total)) / max(abs(np.median(ref_total)), 1e-12))

    energy_conservation = {
        "violation_rate": violation_rate,
        "violation_rate_wilson_ci_95": list(wilson_ci(int(violation.sum()), len(gen_total))),
        "n_violations": int(violation.sum()), "n_total": int(len(gen_total)),
        "worst_violations": sorted(
            [{"incident_energy_gev": float(p4[i, 0]), "generated_total_gev": float(gen_total[i])}
             for i in np.where(violation)[0]],
            key=lambda d: -d["generated_total_gev"],
        )[:20],
    }

    # Does violation rate depend on incident energy? Finer bins than the fidelity report
    # (more events available here), each with its own Wilson CI so a real trend can be
    # told apart from bin-to-bin noise.
    n_vbins = max(4, min(15, len(gen_total) // 300))
    vbin_edges = np.linspace(p4[:, 0].min(), p4[:, 0].max(), n_vbins + 1)
    violation_by_energy = []
    for lo, hi in zip(vbin_edges[:-1], vbin_edges[1:]):
        m = (p4[:, 0] >= lo) & (p4[:, 0] < hi)
        n = int(m.sum())
        if n == 0:
            continue
        k = int(violation[m].sum())
        violation_by_energy.append({
            "energy_range_gev": [float(lo), float(hi)], "n": n, "n_violations": k,
            "violation_rate": k / n, "wilson_ci_95": list(wilson_ci(k, n)),
        })

    # The structural-vs-random-luck test: does resampling a condition that violated once
    # keep violating more often than a condition that never did? Capped at 40 conditions
    # each x 20 repeats (1,600 extra samples total) -- enough for a real comparison
    # without materially adding to the job's runtime.
    rng = np.random.default_rng(args.seed + 2)
    violating_idx = np.where(violation)[0]
    clean_idx = np.where(clean)[0]
    n_repro = min(40, len(violating_idx))
    reproducibility = None
    if n_repro >= 5 and len(clean_idx) >= n_repro:
        chosen_violating = p4[rng.choice(violating_idx, n_repro, replace=False)]
        chosen_control = p4[rng.choice(clean_idx, n_repro, replace=False)]
        t0_repro = time.time()
        reproducibility = reproducibility_test(model, chosen_violating, chosen_control, n_repeats=20, seed=args.seed + 3)
        print(f"[eval_compare] reproducibility test ({n_repro} conditions x 20 repeats x2 sets) "
             f"in {time.time()-t0_repro:.1f}s: violating-set repeat rate="
             f"{reproducibility['violating_conditions']['violation_rate']:.3f}, "
             f"control-set repeat rate={reproducibility['control_conditions']['violation_rate']:.3f}", flush=True)
    clean_subset = None
    if clean.sum() > 10:
        clean_cmp = asdict(compare_1d(ref_total[clean], gen_total[clean]))
        clean_cmp["reference_resolution"] = energy_resolution(ref_total[clean])
        clean_cmp["generated_resolution"] = energy_resolution(gen_total[clean])
        clean_cmp["n"] = int(clean.sum())
        clean_subset = clean_cmp

    ref_feat = high_level_features(ref_ecal, ref_hcal)
    gen_feat = high_level_features(gen_ecal, gen_hcal)
    auc = classifier_two_sample_auc(ref_feat, gen_feat)

    energy_binned = conditional_energy_report(p4[:, 0], ref_total, gen_total)
    gates = acceptance_gates(energy_binned, auc)

    hcal_mask_np = geometry.hcal_mask.numpy()
    occ = occupancy_absolute_error(ref_ecal, gen_ecal, ref_hcal, gen_hcal, hcal_mask_np)

    ref_moments = transverse_moments(ref_ecal, ref_hcal, geometry.ecal_xy_cm.numpy(), geometry.hcal_xy_cm.numpy(), hcal_mask_np)
    gen_moments = transverse_moments(gen_ecal, gen_hcal, geometry.ecal_xy_cm.numpy(), geometry.hcal_xy_cm.numpy(), hcal_mask_np)
    transverse_report = {
        "reference_centroid_r_mean": float(ref_moments[:, 0].mean()), "generated_centroid_r_mean": float(gen_moments[:, 0].mean()),
        "reference_rms_mean": float(ref_moments[:, 1].mean()), "generated_rms_mean": float(gen_moments[:, 1].mean()),
    }

    ref_start = shower_start_layer(ref_hcal, hcal_mask_np)
    gen_start = shower_start_layer(gen_hcal, hcal_mask_np)
    shower_start_report = {"reference_mean": float(ref_start.mean()), "generated_mean": float(gen_start.mean())}

    ref_layers = np.concatenate([ref_ecal.sum(1, keepdims=True), ref_hcal.sum(2)], axis=1)
    gen_layers = np.concatenate([gen_ecal.sum(1, keepdims=True), gen_hcal.sum(2)], axis=1)
    longitudinal_profile = {
        "reference_mean_per_layer": ref_layers.mean(0).tolist(), "reference_std_per_layer": ref_layers.std(0).tolist(),
        "generated_mean_per_layer": gen_layers.mean(0).tolist(), "generated_std_per_layer": gen_layers.std(0).tolist(),
    }

    explicit_energies = [float(x) for x in args.explicit_energies_gev.split(",")]
    from zdc_fastmc.physics import NEUTRON_MASS_GEV
    explicit_conditions = []
    viz_events = []
    for e_gev in explicit_energies:
        p = (e_gev ** 2 - NEUTRON_MASS_GEV ** 2) ** 0.5
        p4_cond = np.array([e_gev, 0.0, 0.0, p], dtype=np.float32)
        g_ecal, g_hcal = sample_repeated(model, p4_cond, args.n_samples_per_condition, seed=int(e_gev) * 97 + 3)
        g_total = g_ecal.sum(1) + g_hcal.sum((1, 2))
        g_violation = g_total > (e_gev * 1.01)
        g_clean = g_total[~g_violation]
        near = np.argsort(np.abs(p4[:, 0] - e_gev))[:max(30, args.n_samples_per_condition)]
        r_total = ref_total[near]
        explicit_conditions.append({
            "incident_energy_gev": e_gev, "n_generated_samples": args.n_samples_per_condition,
            "n_nearby_real_events": len(near),
            "generated_total_mean": float(g_total.mean()), "generated_total_std": float(g_total.std()),
            "energy_conservation_violation_rate": float(g_violation.mean()),
            "generated_total_mean_clean_subset": float(g_clean.mean()) if len(g_clean) else None,
            "nearby_real_total_mean": float(r_total.mean()), "nearby_real_total_std": float(r_total.std()),
            "relative_mean_bias_vs_nearby_real": float((g_total.mean() - r_total.mean()) / max(abs(r_total.mean()), 1e-12)),
            "relative_mean_bias_vs_nearby_real_clean_subset": (
                float((g_clean.mean() - r_total.mean()) / max(abs(r_total.mean()), 1e-12)) if len(g_clean) else None
            ),
        })
        nearest_real_idx = near[0]
        viz_events.append({
            "incident_energy_gev": e_gev,
            "real": {"p4": p4[nearest_real_idx].tolist(), "ecal": ref_ecal[nearest_real_idx].tolist(), "hcal": ref_hcal[nearest_real_idx].tolist()},
            "generated": {"p4": p4_cond.tolist(), "ecal": g_ecal[0].tolist(), "hcal": g_hcal[0].tolist()},
        })

    report = {
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_step": checkpoint["step"],
        "n_real_events": len(p4), "n_generated_events": len(p4),
        "real_energy_range_gev": [float(p4[:, 0].min()), float(p4[:, 0].max())],
        "overall": overall, "classifier_auc": auc,
        "energy_conservation": energy_conservation, "clean_subset_excluding_violations": clean_subset,
        "violation_rate_by_energy": violation_by_energy, "reproducibility_test": reproducibility,
        "energy_binned": energy_binned, "acceptance_gates": gates,
        "occupancy_absolute_error": occ, "transverse_moments": transverse_report,
        "shower_start_layer": shower_start_report, "longitudinal_profile": longitudinal_profile,
        "explicit_condition_scan": explicit_conditions,
        "n_invalid_generated_cells": int((gen_ecal < 0).sum() + (gen_hcal < 0).sum() +
                                         (~np.isfinite(gen_ecal)).sum() + (~np.isfinite(gen_hcal)).sum()),
    }

    if args.gatec_baselines:
        gatec_local = _fetch(args.gatec_baselines, "/tmp/gatec_baselines.json")
        report["gatec_baselines_reference"] = {
            "note": "from the separate Gate C run (20260717), different eval sample, same relative_mean_bias metric definition -- not refit on this job's exact events",
            "data": json.loads(Path(gatec_local).read_text()),
        }
    if args.free_running_history:
        fr_local = _fetch(args.free_running_history, "/tmp/free_running_history.json")
        report["training_trajectory_free_running_bias"] = json.loads(Path(fr_local).read_text())

    (out_local / "eval_report.json").write_text(json.dumps(report, indent=2))
    (out_local / "viz_events.json").write_text(json.dumps(viz_events, indent=2))
    print(f"[eval_compare] DONE. overall relative_mean_bias={overall['relative_mean_bias']:.4f}, "
         f"relative_median_bias={overall['relative_median_bias']:.4f}, "
         f"energy_conservation_violation_rate={energy_conservation['violation_rate']:.4f} "
         f"({energy_conservation['n_violations']}/{energy_conservation['n_total']}), "
         f"clean_subset_bias={clean_subset['relative_mean_bias'] if clean_subset else None}, "
         f"classifier_auc={auc:.4f}, acceptance_gates_passed={gates['passed']}", flush=True)

    if args.out.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        for f in out_local.iterdir():
            fs.put(str(f), f"{args.out.rstrip('/')}/{f.name}")
    else:
        out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
        for f in out_local.iterdir():
            (out_dir / f.name).write_bytes(f.read_bytes())


if __name__ == "__main__":
    main()
