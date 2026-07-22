"""Single container entrypoint for all Vertex CustomJob stages.

Never hard-codes project, region, bucket, or image -- all locations are CLI args or
env vars. Subcommands write their outputs to a caller-supplied GCS (or local) output
prefix so job wiring stays uniform across stages.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zdc_fastmc.geometry import load_geometry_from_probe_tables, save_geometry, load_saved_geometry
from zdc_fastmc.data import write_canonical_npz_shards

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HCAL_CSV = REPO_ROOT / "data" / "geometry" / "hcal_cell_statistics.csv"
DEFAULT_ECAL_CSV = REPO_ROOT / "data" / "geometry" / "ecal_cell_centers.csv"


def _open_out(path: str):
    """Return a writable local path, creating GCS-backed parents via fsspec if needed."""
    if path.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        return fs, path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return None, str(p)


def _write_json(out_prefix: str, name: str, obj: dict) -> None:
    payload = json.dumps(obj, indent=2)
    if out_prefix.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        with fs.open(f"{out_prefix.rstrip('/')}/{name}", "w") as fh:
            fh.write(payload)
    else:
        p = Path(out_prefix) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(payload)


def cmd_geometry(args: argparse.Namespace) -> None:
    geometry, report = load_geometry_from_probe_tables(args.hcal_csv, args.ecal_csv)
    local_tmp = Path("/tmp/geometry.npz")
    save_geometry(geometry, local_tmp, report)
    if args.out.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        fs.put(str(local_tmp), f"{args.out.rstrip('/')}/geometry.npz")
        fs.put(str(local_tmp.with_suffix(".report.json")), f"{args.out.rstrip('/')}/geometry.report.json")
    else:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        local_tmp.rename(out / "geometry.npz")
        local_tmp.with_suffix(".report.json").rename(out / "geometry.report.json")
    print(json.dumps(report, indent=2))


def cmd_data_audit(args: argparse.Namespace) -> None:
    # Reuses scripts/data_audit.py's implementation to avoid duplicating QA logic.
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from data_audit import run_audit  # noqa: E402

    geometry_local = args.geometry
    if geometry_local.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        local_path = "/tmp/geometry.npz"
        fs.get(geometry_local, local_path)
        geometry_local = local_path

    out_dir_local = Path("/tmp/audit_out")
    out_dir_local.mkdir(parents=True, exist_ok=True)
    report = run_audit(args.source, geometry_local, args.limit, out_dir_local, args.tag, args.chunk_size)

    if args.out.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        for f in out_dir_local.iterdir():
            fs.put(str(f), f"{args.out.rstrip('/')}/{f.name}")
    else:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for f in out_dir_local.iterdir():
            f.rename(out / f.name)
    print(json.dumps({"tag": args.tag, "n_events": report["n_events"]}, indent=2))


def cmd_canonical_convert(args: argparse.Namespace) -> None:
    geometry_local = args.geometry
    if geometry_local.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        local_path = "/tmp/geometry.npz"
        fs.get(geometry_local, local_path)
        geometry_local = local_path
    geometry = load_saved_geometry(geometry_local)

    out_dir_local = Path("/tmp/canonical_out")
    out_dir_local.mkdir(parents=True, exist_ok=True)
    is_gcs = args.out.startswith("gs://")
    upload_fs = None
    if is_gcs:
        import gcsfs
        upload_fs = gcsfs.GCSFileSystem()
    else:
        Path(args.out).mkdir(parents=True, exist_ok=True)

    def _upload_and_free(local_path: Path) -> None:
        # Stream each shard out as soon as it's written, instead of buffering the
        # whole dataset locally and uploading only at the very end -- a run that
        # stalls or is simply slower than a fixed timeout allows still leaves usable
        # partial output, and this is directly visible in job logs as it happens
        # (see write_canonical_npz_shards' own progress prints).
        t0 = time.time()
        if is_gcs:
            assert upload_fs is not None
            upload_fs.put(str(local_path), f"{args.out.rstrip('/')}/{local_path.name}")
        else:
            local_path.rename(Path(args.out) / local_path.name)
        print(f"[vertex_entrypoint] uploaded {local_path.name} in {time.time()-t0:.1f}s", flush=True)
        if is_gcs:
            local_path.unlink()

    report = write_canonical_npz_shards(
        args.source, geometry, out_dir_local, chunk_size=args.chunk_size,
        entry_start=args.entry_start, entry_stop=args.entry_stop, shard_events=args.shard_events,
        on_shard_written=_upload_and_free,
    )
    print(json.dumps({"n_events": report["n_events"], "n_shards": len(report["shards"])}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("geometry")
    g.add_argument("--hcal-csv", default=str(DEFAULT_HCAL_CSV))
    g.add_argument("--ecal-csv", default=str(DEFAULT_ECAL_CSV))
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_geometry)

    d = sub.add_parser("data-audit")
    d.add_argument("--source", required=True)
    d.add_argument("--geometry", required=True)
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--tag", required=True)
    d.add_argument("--chunk-size", type=int, default=5000)
    d.add_argument("--out", required=True)
    d.set_defaults(func=cmd_data_audit)

    c = sub.add_parser("canonical-convert")
    c.add_argument("--source", required=True)
    c.add_argument("--geometry", required=True)
    c.add_argument("--entry-start", type=int, default=0)
    c.add_argument("--entry-stop", type=int, default=None)
    c.add_argument("--chunk-size", type=int, default=5000)
    c.add_argument("--shard-events", type=int, default=20000)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_canonical_convert)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
