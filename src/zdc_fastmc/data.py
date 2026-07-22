from __future__ import annotations
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import numpy as np
import torch
from torch.utils.data import Dataset
from . import schema
from .geometry import Geometry


def split_from_event_id(event_id: str) -> str:
    value = int(hashlib.sha256(str(event_id).encode()).hexdigest()[:16], 16) % 100
    return 'train' if value < 80 else ('validation' if value < 90 else 'test')


def validate_arrays(p4, ecal, hcal):
    if p4.ndim != 2 or p4.shape[1] != 4:
        raise ValueError('p4 [N,4] required')
    if ecal.shape != (len(p4), 400):
        raise ValueError('ecal [N,400] required')
    if hcal.shape != (len(p4), 64, 100):
        raise ValueError('hcal [N,64,100] required')
    for name, array in [('p4', p4), ('ecal', ecal), ('hcal', hcal)]:
        if not np.isfinite(array).all():
            raise ValueError(f'{name} has NaN/Inf')
    if (ecal < 0).any() or (hcal < 0).any():
        raise ValueError('negative energy')
    if not np.all(hcal[:, -1, 90:] == 0):
        raise ValueError('layer64 padding nonzero')


class NPZShowerDataset(Dataset):
    """Canonical dataset reader.

    Expected keys: p4 [N,4], ecal [N,400], hcal [N,64,100]. NPZ is the
    portable reference format; for 765k events use sharded NPZ or replace this
    behind the same interface with Zarr on GCS.
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)
        data = np.load(self.path, mmap_mode='r')
        self.p4, self.ecal, self.hcal = data['p4'], data['ecal'], data['hcal']
        validate_arrays(self.p4[: min(128, len(self.p4))], self.ecal[: min(128, len(self.ecal))], self.hcal[: min(128, len(self.hcal))])

    def __len__(self):
        return len(self.p4)

    def __getitem__(self, index):
        return {
            'p4': torch.from_numpy(np.asarray(self.p4[index], dtype=np.float32)),
            'ecal': torch.from_numpy(np.asarray(self.ecal[index], dtype=np.float32)),
            'hcal': torch.from_numpy(np.asarray(self.hcal[index], dtype=np.float32)),
        }


@dataclass
class CanonicalChunk:
    """One chunk's worth of canonicalized events plus per-chunk QA counters."""
    event_id: np.ndarray             # [n] int64, TTree entry index (no explicit event_id branch exists)
    p4_gev: np.ndarray               # [n,4] float32, order [E,px,py,pz]
    vertex_cm: np.ndarray            # [n,3] float64, raw global mm scaled to cm (fixed across dataset, kept per-event for QA)
    ecal_energy_gev: np.ndarray      # [n,400] float32
    hcal_energy_gev: np.ndarray      # [n,64,100] float32
    n_ecal_sentinel_hits: int
    n_hcal_sentinel_hits: int
    ecal_sentinel_energy_gev: float
    hcal_sentinel_energy_gev: float
    n_duplicate_ecal_cells: int
    n_duplicate_hcal_cells: int


RAW_ITER_BRANCHES = [
    "ecal_cellID", "ecal_energy", "hcal_cellID", "hcal_LayerID", "hcal_energy",
    "mcPar_energy", "mcPar_momX", "mcPar_momY", "mcPar_momZ",
    "mcPar_vtxX", "mcPar_vtxY", "mcPar_vtxZ",
]


def iter_canonical_chunks(source: str, geometry: Geometry, chunk_size: int = 2000,
                          entry_start: int = 0, entry_stop: int | None = None):
    """Stream raw myTree events and canonicalize them into dense [400]/[64,100] tensors.

    cellID=-100 is dropped per contract (never a node); its energy and hit count are
    tallied, not discarded silently -- see CanonicalChunk sentinel fields and
    artifacts/audit/preflight.json: energy_sentinel_leakage. Raw hcal_LayerID (1-64) is
    shifted to a 0-indexed canonical layer; native cellID (0-99) is used directly as the
    canonical slot for every layer, matching the geometry table built by
    geometry.derive_geometry_from_root (see schema.py for why this deviates from a
    literal 'trailing ten slots' reading of the spec).
    """
    import uproot
    import awkward as ak

    tree = uproot.open(source)["myTree"]
    mask_np = geometry.hcal_mask.numpy()
    offset = entry_start
    for arrays in tree.iterate(RAW_ITER_BRANCHES, step_size=chunk_size,
                               entry_start=entry_start, entry_stop=entry_stop, library="ak"):
        n = len(arrays["mcPar_energy"])
        event_id = np.arange(offset, offset + n, dtype=np.int64)
        offset += n

        e = np.asarray(ak.firsts(arrays["mcPar_energy"]).to_numpy(), dtype=np.float64)
        px = np.asarray(ak.firsts(arrays["mcPar_momX"]).to_numpy(), dtype=np.float64)
        py = np.asarray(ak.firsts(arrays["mcPar_momY"]).to_numpy(), dtype=np.float64)
        pz = np.asarray(ak.firsts(arrays["mcPar_momZ"]).to_numpy(), dtype=np.float64)
        p4 = np.stack([e, px, py, pz], axis=1).astype(np.float32)

        vx = np.asarray(ak.firsts(arrays["mcPar_vtxX"]).to_numpy(), dtype=np.float64) * schema.POSITION_SCALE_TO_CM
        vy = np.asarray(ak.firsts(arrays["mcPar_vtxY"]).to_numpy(), dtype=np.float64) * schema.POSITION_SCALE_TO_CM
        vz = np.asarray(ak.firsts(arrays["mcPar_vtxZ"]).to_numpy(), dtype=np.float64) * schema.POSITION_SCALE_TO_CM
        vertex_cm = np.stack([vx, vy, vz], axis=1)

        ecal_counts = ak.num(arrays["ecal_cellID"]).to_numpy()
        ecal_event_idx = np.repeat(np.arange(n), ecal_counts)
        ecid = ak.flatten(arrays["ecal_cellID"]).to_numpy()
        een = ak.flatten(arrays["ecal_energy"]).to_numpy()
        esel = ecid != schema.SENTINEL_CELL_ID
        n_ecal_sentinel = int((~esel).sum())
        ecal_sentinel_energy = float(een[~esel].sum())
        eflat_idx = ecal_event_idx[esel] * schema.ECAL_CELLS + ecid[esel]
        if (ecid[esel] < 0).any() or (ecid[esel] >= schema.ECAL_CELLS).any():
            raise ValueError("ecal_cellID outside [0,400) after sentinel removal -- schema assumption violated")
        combo_e, counts_e = np.unique(eflat_idx, return_counts=True)
        n_dup_ecal = int((counts_e > 1).sum())
        ecal_flat = np.zeros(n * schema.ECAL_CELLS, dtype=np.float64)
        np.add.at(ecal_flat, eflat_idx, een[esel])
        ecal = ecal_flat.reshape(n, schema.ECAL_CELLS).astype(np.float32)

        hcal_counts = ak.num(arrays["hcal_cellID"]).to_numpy()
        hcal_event_idx = np.repeat(np.arange(n), hcal_counts)
        hcid = ak.flatten(arrays["hcal_cellID"]).to_numpy()
        hlyr = ak.flatten(arrays["hcal_LayerID"]).to_numpy()
        hen = ak.flatten(arrays["hcal_energy"]).to_numpy()
        hsel = hcid != schema.SENTINEL_CELL_ID
        n_hcal_sentinel = int((~hsel).sum())
        hcal_sentinel_energy = float(hen[~hsel].sum())
        l0 = hlyr[hsel] - 1
        c0 = hcid[hsel]
        if (l0 < 0).any() or (l0 >= schema.HCAL_LAYERS).any() or (c0 < 0).any() or (c0 >= schema.HCAL_PADDED_CELLS).any():
            raise ValueError("hcal (layerID,cellID) outside expected range after sentinel removal -- schema assumption violated")
        per_event_flat = l0 * schema.HCAL_PADDED_CELLS + c0
        hflat_idx = hcal_event_idx[hsel] * (schema.HCAL_LAYERS * schema.HCAL_PADDED_CELLS) + per_event_flat
        combo_h, counts_h = np.unique(hflat_idx, return_counts=True)
        n_dup_hcal = int((counts_h > 1).sum())
        hcal_flat = np.zeros(n * schema.HCAL_LAYERS * schema.HCAL_PADDED_CELLS, dtype=np.float64)
        np.add.at(hcal_flat, hflat_idx, hen[hsel])
        hcal = hcal_flat.reshape(n, schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS).astype(np.float32)

        invalid_energy = float(hcal[:, ~mask_np].sum())
        if invalid_energy > 0:
            raise ValueError(
                f"{invalid_energy:.6g} GeV of HCAL energy landed on channels the derived "
                "geometry marks invalid -- geometry/schema mismatch, must be fixed, not masked away silently"
            )
        hcal[:, ~mask_np] = 0.0

        yield CanonicalChunk(
            event_id, p4, vertex_cm, ecal, hcal,
            n_ecal_sentinel, n_hcal_sentinel, ecal_sentinel_energy, hcal_sentinel_energy,
            n_dup_ecal, n_dup_hcal,
        )


def write_canonical_npz_shards(source: str, geometry: Geometry, out_dir: str | Path,
                               chunk_size: int = 2000, entry_start: int = 0,
                               entry_stop: int | None = None, shard_events: int = 20000,
                               on_shard_written: Callable[[Path], None] | None = None,
                               progress_every_events: int = 40000) -> dict:
    """Convert raw ROOT -> canonical NPZ shards. Returns an aggregate QA report.

    Prints a progress line at least every `progress_every_events` (Vertex job logs are
    the only visibility into a running job; a run with no progress signal at all is
    undebuggable if it stalls or is simply slower than expected -- this cost real time
    once already, see QA_REPORT.md). If `on_shard_written` is given, it is called with
    each shard's local path right after that shard is flushed to disk, so a caller can
    stream the upload (and free local disk) incrementally instead of buffering the
    entire dataset locally before any of it leaves the machine.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    next_progress_at = progress_every_events
    buf_event_id: list[np.ndarray] = []
    buf_p4: list[np.ndarray] = []
    buf_vertex: list[np.ndarray] = []
    buf_ecal: list[np.ndarray] = []
    buf_hcal: list[np.ndarray] = []
    shard_idx = 0
    shards: list[str] = []
    totals: dict[str, object] = {
        "n_events": 0, "n_ecal_sentinel_hits": 0, "n_hcal_sentinel_hits": 0,
        "ecal_sentinel_energy_gev": 0.0, "hcal_sentinel_energy_gev": 0.0,
        "n_duplicate_ecal_cells": 0, "n_duplicate_hcal_cells": 0, "shards": shards,
    }

    n_events = 0
    n_ecal_sentinel_hits = 0
    n_hcal_sentinel_hits = 0
    ecal_sentinel_energy_gev = 0.0
    hcal_sentinel_energy_gev = 0.0
    n_duplicate_ecal_cells = 0
    n_duplicate_hcal_cells = 0

    def _flush() -> None:
        nonlocal shard_idx, buf_event_id, buf_p4, buf_vertex, buf_ecal, buf_hcal
        if not buf_event_id:
            return
        path = out_dir / f"shard_{shard_idx:05d}.npz"
        t_flush0 = time.time()
        np.savez_compressed(
            path,
            event_id=np.concatenate(buf_event_id),
            p4=np.concatenate(buf_p4),
            vertex_cm=np.concatenate(buf_vertex),
            ecal=np.concatenate(buf_ecal),
            hcal=np.concatenate(buf_hcal),
        )
        print(f"[write_canonical_npz_shards] wrote {path.name} "
             f"({sum(len(x) for x in buf_event_id)} events) in {time.time()-t_flush0:.1f}s, "
             f"total elapsed {time.time()-start_time:.1f}s", flush=True)
        shards.append(str(path))
        shard_idx += 1
        buf_event_id, buf_p4, buf_vertex, buf_ecal, buf_hcal = [], [], [], [], []
        if on_shard_written is not None:
            on_shard_written(path)

    pending = 0
    for chunk in iter_canonical_chunks(source, geometry, chunk_size, entry_start, entry_stop):
        buf_event_id.append(chunk.event_id)
        buf_p4.append(chunk.p4_gev)
        buf_vertex.append(chunk.vertex_cm)
        buf_ecal.append(chunk.ecal_energy_gev)
        buf_hcal.append(chunk.hcal_energy_gev)
        pending += len(chunk.event_id)
        n_events += len(chunk.event_id)
        n_ecal_sentinel_hits += chunk.n_ecal_sentinel_hits
        n_hcal_sentinel_hits += chunk.n_hcal_sentinel_hits
        ecal_sentinel_energy_gev += chunk.ecal_sentinel_energy_gev
        hcal_sentinel_energy_gev += chunk.hcal_sentinel_energy_gev
        n_duplicate_ecal_cells += chunk.n_duplicate_ecal_cells
        n_duplicate_hcal_cells += chunk.n_duplicate_hcal_cells
        if n_events >= next_progress_at:
            print(f"[write_canonical_npz_shards] read {n_events} events, "
                 f"elapsed {time.time()-start_time:.1f}s "
                 f"({n_events/(time.time()-start_time):.1f} events/s)", flush=True)
            next_progress_at += progress_every_events
        if pending >= shard_events:
            _flush()
            pending = 0
    _flush()
    print(f"[write_canonical_npz_shards] DONE: {n_events} events, {len(shards)} shards, "
         f"{time.time()-start_time:.1f}s total", flush=True)
    totals.update({
        "n_events": n_events, "n_ecal_sentinel_hits": n_ecal_sentinel_hits,
        "n_hcal_sentinel_hits": n_hcal_sentinel_hits,
        "ecal_sentinel_energy_gev": ecal_sentinel_energy_gev,
        "hcal_sentinel_energy_gev": hcal_sentinel_energy_gev,
        "n_duplicate_ecal_cells": n_duplicate_ecal_cells,
        "n_duplicate_hcal_cells": n_duplicate_hcal_cells,
    })
    (out_dir / "conversion_report.json").write_text(json.dumps(totals, indent=2))
    return totals
