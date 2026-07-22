"""In-memory dataset over the sharded canonical NPZ output of
data.write_canonical_npz_shards, filtered by the immutable split manifest.

Shards are zlib-compressed (np.savez_compressed), which rules out true mmap access to
individual arrays -- each shard must be decompressed once. At full scale (764,940
events, ECAL+HCAL float32) that is ~21 GB, which comfortably fits in memory on any
highmem Vertex machine type, so this loads everything once at construction time rather
than re-reading/re-decompressing shards every epoch (the plan's own guidance: prefer
local staging and large event-major shards over many small repeated reads).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ShardedCanonicalDataset(Dataset):
    def __init__(self, shard_paths: list[str | Path], split_manifest_path: str | Path | None = None,
                split: str | None = None, require_in_training_pool: bool = False):
        """split_manifest_path/split: if given, restrict to events with that split
        label (and, if require_in_training_pool, also drop interpolation-window
        events per artifacts/audit/split_manifest.parquet)."""
        p4_parts, ecal_parts, hcal_parts, event_id_parts = [], [], [], []
        for path in shard_paths:
            data = np.load(path)
            p4_parts.append(data["p4"].astype(np.float32))
            ecal_parts.append(data["ecal"].astype(np.float32))
            hcal_parts.append(data["hcal"].astype(np.float32))
            event_id_parts.append(data["event_id"].astype(np.int64))

        p4 = np.concatenate(p4_parts)
        ecal = np.concatenate(ecal_parts)
        hcal = np.concatenate(hcal_parts)
        event_id = np.concatenate(event_id_parts)

        if split_manifest_path is not None and split is not None:
            manifest = pd.read_parquet(split_manifest_path)
            mask = manifest.set_index("event_id").loc[event_id, "split"].to_numpy() == split
            if require_in_training_pool:
                pool = manifest.set_index("event_id").loc[event_id, "in_training_pool"].to_numpy()
                mask = mask & pool
            p4, ecal, hcal, event_id = p4[mask], ecal[mask], hcal[mask], event_id[mask]

        self.p4 = p4
        self.ecal = ecal
        self.hcal = hcal
        self.event_id = event_id

    @classmethod
    def _from_arrays(cls, p4, ecal, hcal, event_id) -> "ShardedCanonicalDataset":
        ds = cls.__new__(cls)
        ds.p4, ds.ecal, ds.hcal, ds.event_id = p4, ecal, hcal, event_id
        return ds

    def __len__(self) -> int:
        return len(self.p4)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "p4": torch.from_numpy(self.p4[index]),
            "ecal": torch.from_numpy(self.ecal[index]),
            "hcal": torch.from_numpy(self.hcal[index]),
            "event_id": torch.tensor(self.event_id[index], dtype=torch.int64),
        }


def load_split_datasets(shard_paths: list[str | Path], split_manifest_path: str | Path,
                        split_pool_pairs: list[tuple[str, bool]]) -> list[ShardedCanonicalDataset]:
    """Decompress each shard exactly once and slice out one ShardedCanonicalDataset per
    (split, require_in_training_pool) pair in split_pool_pairs. Constructing separate
    ShardedCanonicalDataset(...) instances per split re-reads and re-concatenates every
    shard once per split -- at 20-shard/production scale that redundant raw-array
    memory (2x for train+val) was enough to OOM an n1-standard-8 GPU worker
    (job 1060348681451995136: 'Replicas low on memory: workerpool0')."""
    p4_parts, ecal_parts, hcal_parts, event_id_parts = [], [], [], []
    for path in shard_paths:
        data = np.load(path)
        p4_parts.append(data["p4"].astype(np.float32))
        ecal_parts.append(data["ecal"].astype(np.float32))
        hcal_parts.append(data["hcal"].astype(np.float32))
        event_id_parts.append(data["event_id"].astype(np.int64))
    p4 = np.concatenate(p4_parts)
    ecal = np.concatenate(ecal_parts)
    hcal = np.concatenate(hcal_parts)
    event_id = np.concatenate(event_id_parts)
    del p4_parts, ecal_parts, hcal_parts, event_id_parts

    manifest = pd.read_parquet(split_manifest_path).set_index("event_id").loc[event_id]
    split_col = manifest["split"].to_numpy()
    pool_col = manifest["in_training_pool"].to_numpy()

    out = []
    for split_name, require_pool in split_pool_pairs:
        mask = split_col == split_name
        if require_pool:
            mask = mask & pool_col
        out.append(ShardedCanonicalDataset._from_arrays(p4[mask], ecal[mask], hcal[mask], event_id[mask]))
    return out


def stage_shards_from_gcs(prefix: str, local_dir: str | Path, max_shards: int = 0) -> list[Path]:
    """Download shard_*.npz under a gs:// prefix to local_dir, return sorted local
    paths. If `prefix` is already a local path (no gs:// scheme -- used for local
    dev/smoke testing), just globs it directly, no copy. `max_shards` > 0 stages only
    the first N shards (cheap correctness smoke tests without pulling the full
    dataset)."""
    if not prefix.startswith("gs://"):
        paths = sorted(Path(prefix).glob("shard_*.npz"))
        return paths[:max_shards] if max_shards > 0 else paths
    import gcsfs
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    fs = gcsfs.GCSFileSystem()
    remote_paths = sorted(fs.glob(f"{prefix.rstrip('/')}/shard_*.npz"))
    if max_shards > 0:
        remote_paths = remote_paths[:max_shards]
    local_paths = []
    for remote in remote_paths:
        name = Path(remote).name
        local_path = local_dir / name
        fs.get(remote, str(local_path))
        local_paths.append(local_path)
    return local_paths
