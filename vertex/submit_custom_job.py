"""Submit a Vertex AI CustomJob running the zdc_fastmc container entrypoint.

Never hard-codes project, region, bucket, service account, or image -- all come from
CLI args or environment variables, per one_shot_prompt.md.

Example (data audit on the full dataset, reading straight from GCS, no local staging):

  python vertex/submit_custom_job.py \\
    --project asiop-zdc-1 --region us-central1 \\
    --image us-central1-docker.pkg.dev/asiop-zdc-1/zdc-graphflow-fastmc/zdc-fastmc:gateb-v1 \\
    --display-name zdc-fastmc-gateb-full-audit \\
    --machine-type n1-highmem-16 --boot-disk-gb 100 \\
    --args data-audit --args --source --args gs://asiop-zdc-1-zdc-reco-us-central1/data/myTree_20251117_765k_0to300GeV_neutron_All.root \\
    --args --geometry --args gs://<bucket>/geometry/geometry.npz \\
    --args --limit --args 0 --args --tag --args full --args --out --args gs://<bucket>/runs/<run-id>/audit
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

from google.cloud import aiplatform


def _source_content_hash(repo_root: Path) -> str:
    """Stand-in for a git commit SHA: this repo has no commits yet (see preflight.json)."""
    h = hashlib.sha256()
    for path in sorted((repo_root / "src").rglob("*.py")):
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--display-name", required=True)
    ap.add_argument("--machine-type", default="n1-standard-8")
    ap.add_argument("--boot-disk-gb", type=int, default=100)
    ap.add_argument("--boot-disk-type", default="pd-ssd")
    ap.add_argument("--timeout-seconds", type=int, default=3600)
    ap.add_argument("--staging-bucket", required=True, help="gs://bucket for Vertex job staging")
    ap.add_argument("--service-account", default=None)
    ap.add_argument("--args", action="append", default=[], help="repeatable; container args in order")
    ap.add_argument("--command", action="append", default=[],
                    help="repeatable; overrides the image's ENTRYPOINT (e.g. python scripts/train_primary_model.py)")
    ap.add_argument("--accelerator-type", default=None, help="e.g. NVIDIA_TESLA_T4, NVIDIA_L4, NVIDIA_TESLA_A100")
    ap.add_argument("--accelerator-count", type=int, default=0)
    ap.add_argument("--label", action="append", default=[], help="key=value, repeatable")
    ap.add_argument("--spot", action="store_true",
                    help="use SPOT (preemptible) scheduling -- much cheaper, but the job can be "
                         "killed and requeued at any time; only safe to use with a training script "
                         "that checkpoints and can resume (e.g. train_primary_model.py --resume)")
    ap.add_argument("--restart-on-preemption", action="store_true",
                    help="ask Vertex to auto-restart the replica (same job ID) after preemption, "
                         "instead of the job just failing; combine with --spot")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    labels = {"source-hash": _source_content_hash(repo_root)}
    for kv in args.label:
        k, v = kv.split("=", 1)
        labels[k] = v

    aiplatform.init(project=args.project, location=args.region, staging_bucket=args.staging_bucket)

    machine_spec = {"machine_type": args.machine_type}
    if args.accelerator_type and args.accelerator_count > 0:
        machine_spec["accelerator_type"] = args.accelerator_type
        machine_spec["accelerator_count"] = args.accelerator_count

    container_spec: dict = {"image_uri": args.image, "args": args.args}
    if args.command:
        container_spec["command"] = args.command

    job = aiplatform.CustomJob(
        display_name=args.display_name,
        worker_pool_specs=[{
            "machine_spec": machine_spec,
            "replica_count": 1,
            "disk_spec": {"boot_disk_type": args.boot_disk_type, "boot_disk_size_gb": args.boot_disk_gb},
            "container_spec": container_spec,
        }],
        labels=labels,
    )
    from google.cloud.aiplatform_v1.types.custom_job import Scheduling
    job.submit(
        service_account=args.service_account,
        timeout=args.timeout_seconds,
        scheduling_strategy=Scheduling.Strategy.SPOT if args.spot else None,
        restart_job_on_worker_restart=args.restart_on_preemption,
    )
    print(f"submitted: {job.resource_name}")


if __name__ == "__main__":
    main()
