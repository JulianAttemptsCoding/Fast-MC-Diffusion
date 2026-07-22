from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
import torch
from .contracts import default_hcal_mask
from . import schema


@dataclass(frozen=True)
class Geometry:
    ecal_xy_cm: torch.Tensor          # [400,2]
    hcal_xy_cm: torch.Tensor          # [64,100,2]
    hcal_mask: torch.Tensor           # [64,100]
    hcal_adjacency: torch.Tensor      # [64,100,100]
    hcal_ganged: torch.Tensor | None = None          # [64,100] bool, True where channel sums 2 physical tiles
    hcal_second_moments_cm: torch.Tensor | None = None  # [64,100,3] x_std,y_std,z_std across all hits ever seen at that channel

    def validate(self) -> None:
        if self.ecal_xy_cm.shape != (400, 2): raise ValueError('ECAL geometry must be [400,2]')
        if self.hcal_xy_cm.shape != (64, 100, 2): raise ValueError('HCAL geometry must be [64,100,2]')
        if self.hcal_mask.shape != (64, 100): raise ValueError('HCAL mask must be [64,100]')
        if self.hcal_adjacency.shape != (64, 100, 100): raise ValueError('adjacency must be [64,100,100]')
        if not torch.equal(self.hcal_adjacency, self.hcal_adjacency.transpose(-1,-2)):
            raise ValueError('adjacency must be symmetric')
        if self.hcal_adjacency.diagonal(dim1=-2,dim2=-1).any():
            raise ValueError('adjacency must not contain self edges')
        if self.hcal_ganged is not None and self.hcal_ganged.shape != (64, 100):
            raise ValueError('hcal_ganged must be [64,100]')
        if self.hcal_second_moments_cm is not None and self.hcal_second_moments_cm.shape != (64, 100, 3):
            raise ValueError('hcal_second_moments_cm must be [64,100,3]')


def _adjacency_from_xy(xy: torch.Tensor, valid: int, pitch_cm: float, tolerance_cm: float) -> torch.Tensor:
    out = torch.zeros(100,100,dtype=torch.bool)
    distance = torch.cdist(xy[:valid], xy[:valid])
    neighbor = (distance >= pitch_cm-tolerance_cm) & (distance <= pitch_cm+tolerance_cm)
    neighbor.fill_diagonal_(False)
    out[:valid,:valid] = neighbor
    return out


def synthetic_geometry(pitch_cm: float = 5.4213) -> Geometry:
    """Triangular-lattice test geometry; never substitute for production tables."""
    ecal = torch.tensor([((ix-9.5)*3.0,(iy-9.5)*3.0) for iy in range(20) for ix in range(20)],dtype=torch.float32)
    mask = default_hcal_mask()
    hxy = torch.zeros(64,100,2)
    adjacency = torch.zeros(64,100,100,dtype=torch.bool)
    dx = pitch_cm*math.sqrt(3)/2
    for layer in range(64):
        valid = 100 if layer < 63 else 90
        points=[]
        for col in range(10):
            for row in range(10):
                points.append(((col-4.5)*dx,(row-4.5)*pitch_cm+(col%2)*pitch_cm/2))
        hxy[layer,:valid] = torch.tensor(points[:valid],dtype=torch.float32)
        adjacency[layer] = _adjacency_from_xy(hxy[layer],valid,pitch_cm,0.02)
    geometry=Geometry(ecal,hxy,mask,adjacency); geometry.validate(); return geometry


def load_geometry_csv(path: str | Path, pitch_cm: float = 5.4213,
                      tolerance_cm: float = 0.03) -> Geometry:
    """Load exact readout-channel centroids.

    CSV columns: subsystem, layer, slot, x_cm, y_cm, valid. ECAL layer is 0 and
    slots 0..399. HCAL layers are 1..64 and slots 0..99. Sentinel cellID=-100
    must already be removed. Ganged channels appear once at their recorded centroid.
    """
    ecal = torch.full((400,2),float('nan'))
    hxy = torch.zeros(64,100,2)
    mask = torch.zeros(64,100,dtype=torch.bool)
    with Path(path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            subsystem=row['subsystem'].strip().upper(); slot=int(row['slot'])
            x,y=float(row['x_cm']),float(row['y_cm']); valid=row.get('valid','1') not in {'0','false','False'}
            if subsystem=='ECAL':
                if not 0<=slot<400: raise ValueError(f'bad ECAL slot {slot}')
                ecal[slot]=torch.tensor([x,y])
            elif subsystem=='HCAL':
                layer=int(row['layer'])-1
                if not (0<=layer<64 and 0<=slot<100): raise ValueError('bad HCAL layer/slot')
                hxy[layer,slot]=torch.tensor([x,y]); mask[layer,slot]=valid
            else: raise ValueError(f'unknown subsystem {subsystem}')
    if torch.isnan(ecal).any(): raise ValueError('missing ECAL slots')
    if mask[:-1].sum(-1).tolist()!=[100]*63 or int(mask[-1].sum())!=90:
        raise ValueError('expected 100 channels in layers 1-63 and 90 in layer 64')
    adjacency=torch.stack([_adjacency_from_xy(hxy[layer],int(mask[layer].sum()),pitch_cm,tolerance_cm) for layer in range(64)])
    geometry=Geometry(ecal,hxy,mask,adjacency); geometry.validate(); return geometry


def neighbor_list_from_adjacency(adjacency: torch.Tensor, max_degree: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense [N,N] boolean adjacency -> fixed-width neighbor list.

    Returns (neighbor_idx [N,K] long, neighbor_mask [N,K] bool). Padding uses index 0
    with mask=False (aggregation must multiply by the mask, never rely on the index
    alone). K = max observed degree (interior hex nodes have exactly 6; this repo's
    geometry never needs more), or `max_degree` if given. Converting the geometry's
    static adjacency to this gather-friendly form once avoids ever materializing an
    O(N^2) tensor in the message-passing hot path (see hcal_generator.py).
    """
    n = adjacency.shape[0]
    degrees = adjacency.sum(dim=-1)
    k = max_degree or int(degrees.max().item()) or 1
    neighbor_idx = torch.zeros(n, k, dtype=torch.long)
    neighbor_mask = torch.zeros(n, k, dtype=torch.bool)
    for i in range(n):
        idx = adjacency[i].nonzero(as_tuple=True)[0]
        m = min(len(idx), k)
        neighbor_idx[i, :m] = idx[:m]
        neighbor_mask[i, :m] = True
    return neighbor_idx, neighbor_mask


def geometry_hash(geometry: "Geometry") -> str:
    h = hashlib.sha256()
    tensors = [geometry.ecal_xy_cm, geometry.hcal_xy_cm, geometry.hcal_mask.float(), geometry.hcal_adjacency.float()]
    if geometry.hcal_ganged is not None:
        tensors.append(geometry.hcal_ganged.float())
    if geometry.hcal_second_moments_cm is not None:
        tensors.append(geometry.hcal_second_moments_cm)
    for tensor in tensors:
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def load_geometry_from_probe_tables(
    hcal_stats_csv: str | Path,
    ecal_centers_csv: str | Path,
    ganged_std_threshold_cm: float = 1e-3,
    adjacency_tolerance_cm: float = 0.35,
) -> tuple["Geometry", dict]:
    """Build the exact Geometry contract from full-dataset per-channel probe tables.

    These tables (hcal_cell_statistics.csv, ecal_cell_centers.csv) were produced by an
    independent full-scan (764,940 events, 1,328,832,592 HCAL hits) that aggregates
    every hit per (layer, cell) rather than sampling -- more rigorous than a partial
    scan. A channel's recorded position is *not* always a single fixed point: ~38% of
    HCAL channels are electronically-ganged pairs of adjacent physical hex tiles, and
    for those the raw per-hit position is exactly bimodal (whichever of the two tiles
    was actually hit), not a fixed centroid. Detecting that bimodality (x_std/y_std
    beyond `ganged_std_threshold_cm`) is how the per-layer ganging map is recovered --
    see artifacts/audit/preflight.json / one_shot_prompt.md's "ganging map" blocker,
    which this resolves rather than leaving unrecoverable.

    hcal_stats_csv columns (required): layer, cell, hits, x_mean, y_mean, z_mean,
    x_std, y_std, z_std (all positions already scaled to cm, global frame).
    ecal_centers_csv columns (required): cell_id, x_raw, y_raw, z_raw (mm, global frame).
    """
    import csv as _csv

    ecal_global = np.full((schema.ECAL_CELLS, 3), np.nan, dtype=np.float64)
    with Path(ecal_centers_csv).open(newline="") as handle:
        for row in _csv.DictReader(handle):
            cid = int(row["cell_id"])
            ecal_global[cid] = (float(row["x_raw"]), float(row["y_raw"]), float(row["z_raw"]))
    if np.isnan(ecal_global).any():
        missing = np.nonzero(np.isnan(ecal_global).any(axis=1))[0]
        raise ValueError(f"ecal_centers_csv missing cell_id(s): {missing.tolist()}")
    ecal_local = schema.global_mm_to_local_cm(ecal_global[:, 0], ecal_global[:, 1], ecal_global[:, 2])
    ecal_xy = torch.tensor(ecal_local[:, :2], dtype=torch.float32)

    hcal_xy = torch.zeros(schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS, 2, dtype=torch.float32)
    hcal_mask = torch.zeros(schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS, dtype=torch.bool)
    hcal_ganged = torch.zeros(schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS, dtype=torch.bool)
    hcal_moments = torch.zeros(schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS, 3, dtype=torch.float32)
    hcal_hits = torch.zeros(schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS, dtype=torch.int64)

    n_sentinel_rows = 0
    with Path(hcal_stats_csv).open(newline="") as handle:
        for row in _csv.DictReader(handle):
            layer_raw = int(row["layer"])
            cell = int(row["cell"])
            if cell == schema.SENTINEL_CELL_ID:
                n_sentinel_rows += 1
                continue
            layer0 = layer_raw - 1
            if not (0 <= layer0 < schema.HCAL_LAYERS) or not (0 <= cell < schema.HCAL_PADDED_CELLS):
                raise ValueError(f"hcal_cell_statistics.csv row out of range: layer={layer_raw} cell={cell}")
            x_mean, y_mean, z_mean = float(row["x_mean"]), float(row["y_mean"]), float(row["z_mean"])
            local = schema.global_cm_to_local_cm(np.array([x_mean]), np.array([y_mean]), np.array([z_mean]))[0]
            hcal_xy[layer0, cell] = torch.tensor(local[:2], dtype=torch.float32)
            hcal_mask[layer0, cell] = True
            x_std, y_std, z_std = float(row["x_std"]), float(row["y_std"]), float(row["z_std"])
            hcal_moments[layer0, cell] = torch.tensor([x_std, y_std, z_std], dtype=torch.float32)
            hcal_ganged[layer0, cell] = (x_std > ganged_std_threshold_cm) or (y_std > ganged_std_threshold_cm)
            hcal_hits[layer0, cell] = int(row["hits"])

    total_valid = int(hcal_mask.sum())
    if total_valid != 6390:
        raise ValueError(f"loaded HCAL valid-channel total is {total_valid}, expected 6390")
    per_layer_valid = hcal_mask.sum(dim=-1)
    if per_layer_valid[:-1].tolist() != [100] * 63:
        raise ValueError("expected 100 valid channels in HCAL layers 1-63")
    if int(per_layer_valid[-1]) != 90:
        raise ValueError("expected 90 valid channels in HCAL layer 64")

    def _measure_pitch(points: torch.Tensor) -> float:
        d = torch.cdist(points, points)
        d.fill_diagonal_(float("inf"))
        return float(d.min(dim=-1).values.median())

    hcal_pitch = _measure_pitch(hcal_xy[0][hcal_mask[0]])
    adjacency = torch.stack([
        _adjacency_from_xy_masked(hcal_xy[layer], hcal_mask[layer], hcal_pitch, adjacency_tolerance_cm)
        for layer in range(schema.HCAL_LAYERS)
    ])

    geometry = Geometry(ecal_xy, hcal_xy, hcal_mask, adjacency, hcal_ganged, hcal_moments)
    geometry.validate()

    n_ganged = int(hcal_ganged.sum())
    report = {
        "source": "load_geometry_from_probe_tables",
        "hcal_stats_csv": str(hcal_stats_csv),
        "ecal_centers_csv": str(ecal_centers_csv),
        "n_sentinel_rows_excluded": n_sentinel_rows,
        "measured_hcal_pitch_cm": hcal_pitch,
        "n_ganged_channels": n_ganged,
        "ganged_fraction": n_ganged / total_valid,
        "geometry_hash": geometry_hash(geometry),
        "ecal_channels": schema.ECAL_CELLS,
        "hcal_valid_channels": total_valid,
    }
    return geometry, report


def _adjacency_from_xy_masked(xy: torch.Tensor, mask: torch.Tensor, pitch_cm: float, tolerance_cm: float) -> torch.Tensor:
    """Neighbor graph among mask==True rows only; positions of masked-out rows are ignored.

    Unlike `_adjacency_from_xy`, valid rows need not be contiguous (native-cellID layout
    leaves gaps at the invalid slots, e.g. layer 64's multiples of ten).
    """
    idx = mask.nonzero(as_tuple=True)[0]
    out = torch.zeros(xy.shape[0], xy.shape[0], dtype=torch.bool)
    if len(idx) < 2:
        return out
    sub = xy[idx]
    distance = torch.cdist(sub, sub)
    neighbor = (distance >= pitch_cm - tolerance_cm) & (distance <= pitch_cm + tolerance_cm)
    neighbor.fill_diagonal_(False)
    out[idx.unsqueeze(1), idx.unsqueeze(0)] = neighbor
    return out


def derive_geometry_from_root(
    source: str,
    max_scan_events: int = 100_000,
    chunk_size: int = 5_000,
    adjacency_tolerance_cm: float = 0.35,
) -> tuple["Geometry", dict]:
    """Derive the exact readout-channel geometry directly from the raw ntuple.

    No separate geometry CSV exists for this dataset (data/geometry/README.txt says so
    explicitly). Cell positions are confirmed fixed per (subsystem, layerID, cellID) --
    see artifacts/audit/preflight.json: cell_position_stability -- so one observed
    occurrence of a channel fixes its centroid forever; this function scans events
    (in chunks, streaming) until every expected channel has been seen at least once or
    `max_scan_events` is exhausted, then builds the same `Geometry` contract used
    elsewhere, plus a report dict with scan depth, measured pitch, and any shortfall.
    """
    import uproot
    import awkward as ak

    expected_hcal_valid = {layer0: len(schema.hcal_layer_valid_native_ids(layer0 + 1)) for layer0 in range(schema.HCAL_LAYERS)}

    ecal_pos: dict[int, tuple[float, float, float]] = {}
    hcal_pos: dict[tuple[int, int], tuple[float, float, float]] = {}

    tree = uproot.open(source)["myTree"]
    n_scanned = 0
    for arrays in tree.iterate(
        ["ecal_cellID", "ecal_posX", "ecal_posY", "ecal_posZ",
         "hcal_cellID", "hcal_LayerID", "hcal_posX", "hcal_posY", "hcal_posZ"],
        step_size=chunk_size, entry_stop=max_scan_events, library="ak",
    ):
        n_events_chunk = len(arrays["ecal_cellID"])
        n_scanned += n_events_chunk

        eid = ak.flatten(arrays["ecal_cellID"]).to_numpy()
        ex = ak.flatten(arrays["ecal_posX"]).to_numpy()
        ey = ak.flatten(arrays["ecal_posY"]).to_numpy()
        ez = ak.flatten(arrays["ecal_posZ"]).to_numpy()
        for cid, x, y, z in zip(eid, ex, ey, ez):
            if int(cid) not in ecal_pos:
                ecal_pos[int(cid)] = (float(x), float(y), float(z))

        hid = ak.flatten(arrays["hcal_cellID"]).to_numpy()
        hlayer = ak.flatten(arrays["hcal_LayerID"]).to_numpy()
        hx = ak.flatten(arrays["hcal_posX"]).to_numpy()
        hy = ak.flatten(arrays["hcal_posY"]).to_numpy()
        hz = ak.flatten(arrays["hcal_posZ"]).to_numpy()
        valid = hid != schema.SENTINEL_CELL_ID
        for cid, layer, x, y, z in zip(hid[valid], hlayer[valid], hx[valid], hy[valid], hz[valid]):
            key = (int(layer) - 1, int(cid))
            if key not in hcal_pos:
                hcal_pos[key] = (float(x), float(y), float(z))

        ecal_done = len(ecal_pos) >= schema.ECAL_CELLS
        hcal_counts: dict[int, int] = {}
        for (layer0, _cid) in hcal_pos:
            hcal_counts[layer0] = hcal_counts.get(layer0, 0) + 1
        hcal_done = all(hcal_counts.get(layer0, 0) >= expected_hcal_valid[layer0] for layer0 in range(schema.HCAL_LAYERS))
        if ecal_done and hcal_done:
            break

    report: dict = {"events_scanned": n_scanned, "max_scan_events": max_scan_events}

    if len(ecal_pos) != schema.ECAL_CELLS:
        raise ValueError(f"ECAL geometry incomplete after scanning {n_scanned} events: found {len(ecal_pos)}/{schema.ECAL_CELLS} cellIDs. Increase max_scan_events.")
    for layer0, expected in expected_hcal_valid.items():
        found = sum(1 for (l0, _c) in hcal_pos if l0 == layer0)
        if found != expected:
            raise ValueError(f"HCAL layer {layer0+1} geometry incomplete after scanning {n_scanned} events: found {found}/{expected} cellIDs. Increase max_scan_events.")

    ecal_global = np.array([ecal_pos[c] for c in range(schema.ECAL_CELLS)], dtype=np.float64)
    ecal_local = schema.global_mm_to_local_cm(ecal_global[:, 0], ecal_global[:, 1], ecal_global[:, 2])
    ecal_xy = torch.tensor(ecal_local[:, :2], dtype=torch.float32)

    hcal_xy = torch.zeros(schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS, 2, dtype=torch.float32)
    hcal_mask = torch.zeros(schema.HCAL_LAYERS, schema.HCAL_PADDED_CELLS, dtype=torch.bool)
    for (layer0, cid), (x, y, z) in hcal_pos.items():
        local = schema.global_mm_to_local_cm(np.array([x]), np.array([y]), np.array([z]))[0]
        hcal_xy[layer0, cid] = torch.tensor(local[:2], dtype=torch.float32)
        hcal_mask[layer0, cid] = True

    total_hcal_valid = int(hcal_mask.sum())
    if total_hcal_valid != 6390:
        raise ValueError(f"Derived HCAL valid-channel total is {total_hcal_valid}, expected 6390")

    # Empirically measure pitch from nearest-neighbor spacing (do not trust config blindly).
    def _measure_pitch(points: torch.Tensor) -> float:
        if len(points) < 2:
            return float("nan")
        d = torch.cdist(points, points)
        d.fill_diagonal_(float("inf"))
        return float(d.min(dim=-1).values.median())

    ecal_pitch = _measure_pitch(ecal_xy)
    hcal_pitch = _measure_pitch(hcal_xy[0][hcal_mask[0]])
    report["measured_ecal_pitch_cm"] = ecal_pitch
    report["measured_hcal_pitch_cm"] = hcal_pitch

    adjacency = torch.stack([
        _adjacency_from_xy_masked(hcal_xy[layer], hcal_mask[layer], hcal_pitch, adjacency_tolerance_cm)
        for layer in range(schema.HCAL_LAYERS)
    ])

    geometry = Geometry(ecal_xy, hcal_xy, hcal_mask, adjacency)
    geometry.validate()
    report["geometry_hash"] = geometry_hash(geometry)
    report["ecal_channels"] = len(ecal_pos)
    report["hcal_valid_channels"] = total_hcal_valid
    return geometry, report


def save_geometry(geometry: "Geometry", path: str | Path, report: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ganged = geometry.hcal_ganged if geometry.hcal_ganged is not None else torch.zeros_like(geometry.hcal_mask)
    moments = (geometry.hcal_second_moments_cm if geometry.hcal_second_moments_cm is not None
              else torch.zeros(*geometry.hcal_mask.shape, 3, dtype=torch.float32))
    np.savez(
        path,
        ecal_xy_cm=geometry.ecal_xy_cm.numpy(),
        hcal_xy_cm=geometry.hcal_xy_cm.numpy(),
        hcal_mask=geometry.hcal_mask.numpy(),
        hcal_adjacency=geometry.hcal_adjacency.numpy(),
        hcal_ganged=ganged.numpy(),
        hcal_second_moments_cm=moments.numpy(),
    )
    if report is not None:
        path.with_suffix(".report.json").write_text(json.dumps(report, indent=2))


def load_saved_geometry(path: str | Path) -> "Geometry":
    data = np.load(path)
    geometry = Geometry(
        torch.tensor(data["ecal_xy_cm"], dtype=torch.float32),
        torch.tensor(data["hcal_xy_cm"], dtype=torch.float32),
        torch.tensor(data["hcal_mask"], dtype=torch.bool),
        torch.tensor(data["hcal_adjacency"], dtype=torch.bool),
        torch.tensor(data["hcal_ganged"], dtype=torch.bool) if "hcal_ganged" in data else None,
        torch.tensor(data["hcal_second_moments_cm"], dtype=torch.float32) if "hcal_second_moments_cm" in data else None,
    )
    geometry.validate()
    return geometry
