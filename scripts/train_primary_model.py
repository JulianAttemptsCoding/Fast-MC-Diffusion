"""Train the primary ZDCFastMC hurdle-graph model against the full canonical dataset.

Stages shards from GCS to local disk once, builds train/validation datasets from the
immutable split manifest (never touches split=='test'), runs teacher-forced training
with the KL-warmup schedule and finite-gradient guard, checkpoints periodically, runs
a free-running rollout validation pass (not just teacher-forced loss -- teacher-forced
metrics alone are never sufficient per one_shot_prompt.md), and writes a trial-ledger
row plus the final checkpoint/history to GCS.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from zdc_fastmc.geometry import load_saved_geometry
from zdc_fastmc.model import ZDCFastMC
from zdc_fastmc.train import train_step, teacher_forcing_schedule
from zdc_fastmc.shard_dataset import ShardedCanonicalDataset, load_split_datasets, stage_shards_from_gcs
from zdc_fastmc.evaluate import compare_1d, classifier_two_sample_auc, high_level_features


def _fetch(path: str, local: str) -> str:
    if path.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        fs.get(path, local)
        return local
    return path


def sync_output(out_local: Path, out_dest: str) -> None:
    """Push everything written so far to out_dest. Called after every epoch (not just at
    the end of main()) so a Vertex timeout kill -- which bypasses all Python code, including
    the try/except and any code after it -- does not silently discard checkpoints, history,
    and free-running eval results that were only ever written to local /tmp (observed risk:
    a full-spec-architecture GPU pilot's per-epoch time made the 6h job timeout plausible
    before all 15 epochs could complete)."""
    if out_dest.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        for f in out_local.iterdir():
            fs.put(str(f), f"{out_dest.rstrip('/')}/{f.name}")
    else:
        out_dir = Path(out_dest)
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in out_local.iterdir():
            data = f.read_bytes()
            (out_dir / f.name).write_bytes(data)


def sync_file(local_path: Path, out_dest: str) -> None:
    """Push a single file to out_dest, without re-uploading the rest of out_local. Used for
    the intra-epoch checkpoint (every checkpoint_every_steps), which otherwise called
    sync_output and re-uploaded the full, ever-growing history.json/free_running_history.json
    (observed at 80MB+ by epoch 15, only changing at epoch boundaries) on every single one of
    the ~18 intra-epoch syncs per epoch -- pure wasted network time that grows worse as
    training progresses and history.json keeps growing."""
    if out_dest.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        fs.put(str(local_path), f"{out_dest.rstrip('/')}/{local_path.name}")
    else:
        out_dir = Path(out_dest)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / local_path.name).write_bytes(local_path.read_bytes())


def try_resume(out_dest: str) -> dict | None:
    """Look for a checkpoint already written to out_dest by an earlier attempt at the same
    run (i.e. --resume passed --out pointing at a prior job's output). Returns the loaded
    checkpoint plus prior history/free_running_history if found, else None (fresh start).
    This is what lets a full-scale training run (e.g. 611k events x 100 epochs per
    configs/train.yaml) be split into a chain of separate <=9h Vertex jobs -- no single
    CustomJob can realistically run for the multi-day span that would otherwise require,
    and a preempted or timed-out job must not discard prior epochs' progress."""
    local_dir = Path("/tmp/resume")
    for stale in ("last.pt", "history.json", "free_running_history.json"):
        (local_dir / stale).unlink(missing_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)
    if out_dest.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        ckpt_remote = f"{out_dest.rstrip('/')}/last.pt"
        if not fs.exists(ckpt_remote):
            return None
        fs.get(ckpt_remote, str(local_dir / "last.pt"))
        for name in ("history.json", "free_running_history.json"):
            remote = f"{out_dest.rstrip('/')}/{name}"
            if fs.exists(remote):
                fs.get(remote, str(local_dir / name))
    else:
        src = Path(out_dest)
        if not (src / "last.pt").exists():
            return None
        for name in ("last.pt", "history.json", "free_running_history.json"):
            if (src / name).exists():
                (local_dir / name).write_bytes((src / name).read_bytes())

    checkpoint = torch.load(local_dir / "last.pt", map_location="cpu")
    history = json.loads((local_dir / "history.json").read_text()) if (local_dir / "history.json").exists() else []
    free_running_history = (
        json.loads((local_dir / "free_running_history.json").read_text())
        if (local_dir / "free_running_history.json").exists() else []
    )
    return {"checkpoint": checkpoint, "history": history, "free_running_history": free_running_history}


def should_early_stop(free_running_history: list[dict], metric: str, patience: int, current_epoch: int) -> tuple[bool, dict | None]:
    """True (plus the best-so-far eval row) once `metric` hasn't improved (lower-is-better)
    for `patience` epochs, judged against the full free_running_history -- including rows
    carried over from earlier --resume chain links, so patience isn't reset to zero every
    time a chain link restarts."""
    if patience <= 0 or not free_running_history:
        return False, None
    best = min(free_running_history, key=lambda r: r[metric])
    return (current_epoch - best["epoch"]) >= patience, best


def free_running_eval(model: ZDCFastMC, val_ds: ShardedCanonicalDataset, n_eval: int, seed: int = 999) -> dict:
    model.eval()
    n_eval = min(n_eval, len(val_ds))
    idx = np.linspace(0, len(val_ds) - 1, n_eval).astype(int)
    ref_ecal = val_ds.ecal[idx]
    ref_hcal = val_ds.hcal[idx]
    p4 = torch.from_numpy(val_ds.p4[idx])
    gen_ecal, gen_hcal = [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(n_eval):
            shower = model.sample(p4[i:i + 1], seed=seed + i)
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
    n_invalid = int((gen_ecal < 0).sum() + (gen_hcal < 0).sum() + (~np.isfinite(gen_ecal)).sum() + (~np.isfinite(gen_hcal)).sum())
    return {
        "n_eval": n_eval, "latency_s_per_event": elapsed / max(n_eval, 1),
        "total_relative_mean_bias": total_cmp.relative_mean_bias,
        "total_wasserstein1": total_cmp.wasserstein1, "total_ks": total_cmp.ks, "total_js": total_cmp.js,
        "high_level_classifier_auc": auc, "n_invalid_generated_cells": n_invalid,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-gcs-prefix", required=True)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = stage all shards; otherwise stage only the first N (for cheap smoke tests)")
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--out", required=True, help="local or gs:// output prefix for checkpoints/history/trial ledger")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--n-train-events", type=int, default=0, help="0 = use all available training-pool events")
    ap.add_argument("--n-val-events", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--kl-warmup-fraction", type=float, default=0.2)
    ap.add_argument("--cond-dim", type=int, default=128)
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--hcal-width", type=int, default=128)
    ap.add_argument("--message-blocks", type=int, default=4)
    ap.add_argument("--free-running-eval-events", type=int, default=100)
    ap.add_argument("--free-running-eval-every-epochs", type=int, default=1)
    ap.add_argument("--checkpoint-every-steps", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--resume", action="store_true",
                    help="if a checkpoint already exists at --out, continue from it instead of "
                         "starting fresh (chains a long run across multiple <=job-timeout Vertex jobs)")
    ap.add_argument("--max-runtime-seconds", type=int, default=0,
                    help="0 = unbounded; otherwise stop cleanly after the epoch that crosses this "
                         "wall-clock budget so the job exits before Vertex's hard timeout kills it "
                         "mid-epoch, letting a continuation job (--resume, same --out) pick up cleanly")
    ap.add_argument("--early-stop-patience", type=int, default=0,
                    help="0 = disabled; otherwise stop (cleanly, after syncing) once "
                         "--early-stop-metric hasn't improved for this many epochs, evaluated against "
                         "the full free_running_history including epochs from earlier --resume chain "
                         "links, not just this process's own epochs")
    ap.add_argument("--early-stop-metric", default="total_relative_mean_bias",
                    help="key into the free-running eval dict to track for early stopping; lower is better")
    args = ap.parse_args()

    device = torch.device(args.device)
    print(f"[train_primary_model] device={device}, cuda_available={torch.cuda.is_available()}", flush=True)
    if device.type == "cuda":
        # Batch size / hcal_width / message_blocks are fixed for the whole job, so cuDNN can
        # safely autotune the fastest kernels for these exact shapes instead of using its
        # generic default -- no effect on numerics, only on which equivalent algorithm runs.
        torch.backends.cudnn.benchmark = True

    local_shard_dir = Path("/tmp/shards")
    t0 = time.time()
    shard_paths = stage_shards_from_gcs(args.shards_gcs_prefix, local_shard_dir, args.max_shards)
    print(f"[train_primary_model] staged {len(shard_paths)} shards in {time.time()-t0:.1f}s", flush=True)

    geometry_local = _fetch(args.geometry, "/tmp/geometry.npz")
    geometry = load_saved_geometry(geometry_local)

    split_manifest_local = _fetch(args.split_manifest, "/tmp/split_manifest.parquet")

    t0 = time.time()
    train_ds, val_ds = load_split_datasets(
        shard_paths, split_manifest_local, [("train", True), ("validation", False)]
    )
    print(f"[train_primary_model] loaded datasets in {time.time()-t0:.1f}s: "
         f"{len(train_ds)} train (pool), {len(val_ds)} validation", flush=True)

    if args.n_train_events > 0 and args.n_train_events < len(train_ds):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(train_ds), args.n_train_events, replace=False)
        train_ds.p4, train_ds.ecal, train_ds.hcal, train_ds.event_id = (
            train_ds.p4[idx], train_ds.ecal[idx], train_ds.hcal[idx], train_ds.event_id[idx]
        )
    if args.n_val_events > 0 and args.n_val_events < len(val_ds):
        val_ds.p4, val_ds.ecal, val_ds.hcal, val_ds.event_id = (
            val_ds.p4[:args.n_val_events], val_ds.ecal[:args.n_val_events],
            val_ds.hcal[:args.n_val_events], val_ds.event_id[:args.n_val_events]
        )
    print(f"[train_primary_model] using {len(train_ds)} train / {len(val_ds)} val events this run", flush=True)

    torch.manual_seed(args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=True)
    model = ZDCFastMC(geometry=geometry, cond_dim=args.cond_dim, latent_dim=args.latent_dim,
                      hcal_width=args.hcal_width, message_blocks=args.message_blocks).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_primary_model] model has {n_params} parameters", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_local = Path("/tmp/train_out")
    out_local.mkdir(parents=True, exist_ok=True)
    total_steps = max(1, args.epochs * len(loader))
    start_epoch = 0
    step = 0
    history = []
    free_running_history = []
    resume_state = try_resume(args.out) if args.resume else None
    if resume_state is not None:
        model.load_state_dict(resume_state["checkpoint"]["model"])
        optimizer.load_state_dict(resume_state["checkpoint"]["optimizer"])
        step = resume_state["checkpoint"]["step"]
        start_epoch = resume_state["checkpoint"]["epoch"] + 1
        history = resume_state["history"]
        free_running_history = resume_state["free_running_history"]
        print(f"[train_primary_model] resumed from epoch {start_epoch - 1} (step {step}), "
             f"{len(history)} prior history rows, {len(free_running_history)} prior eval rows", flush=True)
    elif args.resume:
        print("[train_primary_model] --resume passed but no checkpoint found at --out; starting fresh", flush=True)

    run_start = time.time()
    failure_reason = None
    stopped_for_runtime_budget = False
    stopped_for_early_stop = False
    try:
        for epoch in range(start_epoch, args.epochs):
            epoch_metrics = []
            true_context_prob = teacher_forcing_schedule(epoch, args.epochs)
            for raw in loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in raw.items() if k != "event_id"}
                m = train_step(model, batch, optimizer, step=step, total_steps=total_steps,
                               kl_warmup_fraction=args.kl_warmup_fraction,
                               true_context_prob=true_context_prob)
                m["epoch"] = epoch; m["step"] = step; m["true_context_prob"] = true_context_prob
                epoch_metrics.append(m)
                history.append(m)
                step += 1
                if step % args.checkpoint_every_steps == 0:
                    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "step": step, "epoch": epoch - 1}, out_local / "last.pt")
                    sync_file(out_local / "last.pt", args.out)
            summary = {k: float(np.mean([x[k] for x in epoch_metrics])) for k in epoch_metrics[0] if k not in ("epoch", "step")}
            summary["epoch"] = epoch
            print(f"[train_primary_model] epoch {epoch} summary: {json.dumps(summary)}", flush=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "step": step, "epoch": epoch}, out_local / "last.pt")

            if (epoch + 1) % args.free_running_eval_every_epochs == 0 or epoch == args.epochs - 1:
                fr = free_running_eval(model.cpu(), val_ds, args.free_running_eval_events)
                model.to(device)
                fr["epoch"] = epoch
                free_running_history.append(fr)
                print(f"[train_primary_model] epoch {epoch} FREE-RUNNING eval: {json.dumps(fr)}", flush=True)

            (out_local / "history.json").write_text(json.dumps(history, indent=2))
            (out_local / "free_running_history.json").write_text(json.dumps(free_running_history, indent=2))
            sync_output(out_local, args.out)
            print(f"[train_primary_model] epoch {epoch} synced to {args.out}", flush=True)

            stop_early, best = should_early_stop(free_running_history, args.early_stop_metric, args.early_stop_patience, epoch)
            if stop_early:
                stopped_for_early_stop = True
                print(f"[train_primary_model] early stopping: {args.early_stop_metric} last improved at "
                     f"epoch {best['epoch']} ({best[args.early_stop_metric]:.4g}), no improvement for "
                     f"{epoch - best['epoch']} epochs (patience={args.early_stop_patience})", flush=True)
                break

            if args.max_runtime_seconds > 0 and (time.time() - run_start) >= args.max_runtime_seconds:
                stopped_for_runtime_budget = True
                print(f"[train_primary_model] hit max-runtime-seconds budget ({args.max_runtime_seconds}s) "
                     f"after epoch {epoch}; stopping cleanly so a --resume continuation job can pick up "
                     f"at epoch {epoch + 1}.", flush=True)
                break
    except FloatingPointError as exc:
        failure_reason = str(exc)
        print(f"[train_primary_model] TRAINING FAILED: {failure_reason}", flush=True)

    duration_s = time.time() - run_start
    (out_local / "history.json").write_text(json.dumps(history, indent=2))
    (out_local / "free_running_history.json").write_text(json.dumps(free_running_history, indent=2))

    ledger_row = {
        "run_id": args.run_id, "created_utc": pd.Timestamp.utcnow().isoformat(),
        "n_train_events": len(train_ds), "n_val_events": len(val_ds),
        "epochs": args.epochs, "start_epoch": start_epoch, "batch_size": args.batch_size, "lr": args.lr,
        "hcal_width": args.hcal_width, "message_blocks": args.message_blocks,
        "n_params": n_params, "device": str(device), "seed": args.seed,
        "duration_s_this_job": duration_s, "n_steps": step,
        "resumed": resume_state is not None, "stopped_for_runtime_budget": stopped_for_runtime_budget,
        "stopped_for_early_stop": stopped_for_early_stop,
        "final_train_loss": history[-1]["total"] if history and not failure_reason else None,
        "failure_reason": failure_reason,
    }
    if free_running_history:
        ledger_row.update({f"free_running_final_{k}": v for k, v in free_running_history[-1].items() if k not in ("epoch",)})
    pd.DataFrame([ledger_row]).to_parquet(out_local / "trial_ledger_row.parquet")
    print(f"[train_primary_model] DONE in {duration_s:.1f}s, failure_reason={failure_reason}", flush=True)

    sync_output(out_local, args.out)

    if failure_reason:
        sys.exit(1)


if __name__ == "__main__":
    main()
