from __future__ import annotations
import os

def required_vertex_env():
    keys=['GCP_PROJECT_ID','GCP_REGION','GCS_CANONICAL_URI','GCS_RUNS_URI','ARTIFACT_REGISTRY_IMAGE']
    missing=[k for k in keys if not os.getenv(k)]
    if missing: raise RuntimeError('Missing Vertex configuration: '+', '.join(missing))
    return {k:os.environ[k] for k in keys}
