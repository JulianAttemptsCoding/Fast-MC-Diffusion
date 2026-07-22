"""Single source of truth for the myTree raw ntuple schema and the global-to-local
detector frame transform, resolved by direct inspection in artifacts/audit/preflight.json.

Every numeric constant here is either a resolved, evidence-backed fact (see preflight)
or explicitly marked UNCONFIRMED. UNCONFIRMED items are documented assumptions, not
silent guesses: they are propagated into every manifest this module's outputs feed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

TREE_NAME = "myTree"

BRANCH_MAPPING = {
    "ecal_cell_id": "ecal_cellID",
    "ecal_signal": "ecal_energy",
    "ecal_x": "ecal_posX",
    "ecal_y": "ecal_posY",
    "ecal_z": "ecal_posZ",
    "hcal_cell_id": "hcal_cellID",
    "hcal_layer_id": "hcal_LayerID",
    "hcal_signal": "hcal_energy",
    "hcal_x": "hcal_posX",
    "hcal_y": "hcal_posY",
    "hcal_z": "hcal_posZ",
    "truth_pdg": "mcPar_PDG",
    "truth_mass": "mcPar_mass",
    "truth_energy": "mcPar_energy",
    "truth_px": "mcPar_momX",
    "truth_py": "mcPar_momY",
    "truth_pz": "mcPar_momZ",
    "truth_vtx_x": "mcPar_vtxX",
    "truth_vtx_y": "mcPar_vtxY",
    "truth_vtx_z": "mcPar_vtxZ",
}

RAW_BRANCHES = sorted(set(BRANCH_MAPPING.values()))

SENTINEL_CELL_ID = -100

# Raw positions are millimetres in a GLOBAL simulation frame; multiply by this to get cm.
POSITION_SCALE_TO_CM = 0.1

# Local detector frame (origin + orthonormal axes), resolved by direct inspection and
# independently cross-validated against embedded ROOT histogram axis ranges
# (see artifacts/audit/preflight.json: position_units_and_frame). Values already in cm.
DETECTOR_FRAME_ORIGIN_CM = (-90.84772338867188, -1.5149999618530274, 3572.5453125000004)
DETECTOR_FRAME_X_AXIS = (2.8386866559830266e-05, 0.9999962305248008, -0.0027455655838815353)
DETECTOR_FRAME_Y_AXIS = (-0.9999465550770869, 0.0, -0.010338616419355578)
DETECTOR_FRAME_Z_AXIS = (-0.01033857744819739, 0.002745712328265261, 0.9999427858033467)

ENERGY_SEMANTICS = "raw_edep"
ENERGY_SEMANTICS_CONFIDENCE = (
    "data-inferred, not human-confirmed: cell energies are continuous unquantized "
    "doubles down to ~1e-13 GeV (float noise floor, not ADC digitization steps), and "
    "visible/incident sampling fraction is ~2-3% mean / ~1.85% median (consistent with "
    "raw active-material energy deposit in a sampling calorimeter, not calibrated response)."
)
VERTEX_MODE = "fixed"

GEANT4_VERSION = "UNCONFIRMED"
PHYSICS_LIST = "UNCONFIRMED (FTFP_BERT plausible per plan.md/RESEARCH_FINAL.md, not verified in data)"
PRODUCTION_CUTS = "UNCONFIRMED"

ECAL_CELLS = 400
HCAL_LAYERS = 64
HCAL_PADDED_CELLS = 100
# Native cellID (0-99) is used directly as the canonical slot index for every layer.
# Layers 1-63 (raw hcal_LayerID) are fully populated (100/100). Layer 64 (raw) has
# exactly 90 valid native cellIDs; the invalid 10 are every multiple of ten,
# {0,10,20,...,90} -- NOT the trailing slots [90:100] as a simplified reading of the
# spec would suggest. Confirmed deterministic over a 15,000-event sample; re-verified
# at full-data scale by geometry derivation (see geometry.py derive_geometry_from_root).
HCAL_LAYER64_INVALID_NATIVE_IDS = frozenset(range(0, 100, 10))


@dataclass(frozen=True)
class ResolvedManifest:
    """What Phase 0 established, for embedding into every downstream artifact."""
    energy_semantics: str = ENERGY_SEMANTICS
    energy_semantics_confidence: str = ENERGY_SEMANTICS_CONFIDENCE
    vertex_mode: str = VERTEX_MODE
    geant4_version: str = GEANT4_VERSION
    physics_list: str = PHYSICS_LIST
    production_cuts: str = PRODUCTION_CUTS
    position_scale_to_cm: float = POSITION_SCALE_TO_CM
    sentinel_cell_id: int = SENTINEL_CELL_ID
    notes: tuple[str, ...] = field(default_factory=lambda: (
        "Ganging map (which readout channels represent 1 vs 2 physical hex tiles) is "
        "UNCONFIRMED and unrecoverable from readout-level data alone; per-channel ganged "
        "count defaults to 1 (unknown) everywhere. True-physics tile mode is NOT supported.",
        "Reference Geant4 timing benchmark has not been run; no speedup claims are valid "
        "until it is.",
        "Gates in one_shot_prompt.md that require Geant4 version/physics list/ganging map "
        "are explicitly overridden by user instruction to proceed; this is a documented "
        "scope decision, not a silent omission.",
    ))


def _frame_rotation() -> np.ndarray:
    return np.stack([
        np.asarray(DETECTOR_FRAME_X_AXIS, dtype=np.float64),
        np.asarray(DETECTOR_FRAME_Y_AXIS, dtype=np.float64),
        np.asarray(DETECTOR_FRAME_Z_AXIS, dtype=np.float64),
    ])


def global_cm_to_local_cm(px_cm: np.ndarray, py_cm: np.ndarray, pz_cm: np.ndarray) -> np.ndarray:
    """Global-frame positions already in cm -> local ECAL/HCAL-frame positions [cm], shape [...,3]."""
    origin = np.asarray(DETECTOR_FRAME_ORIGIN_CM, dtype=np.float64)
    rotation = _frame_rotation()
    global_cm = np.stack([px_cm, py_cm, pz_cm], axis=-1)
    return (global_cm - origin) @ rotation.T


def global_mm_to_local_cm(px_mm: np.ndarray, py_mm: np.ndarray, pz_mm: np.ndarray) -> np.ndarray:
    """Raw global-frame positions [mm] -> local ECAL/HCAL-frame positions [cm], shape [...,3]."""
    return global_cm_to_local_cm(px_mm * POSITION_SCALE_TO_CM, py_mm * POSITION_SCALE_TO_CM, pz_mm * POSITION_SCALE_TO_CM)


def hcal_layer_valid_native_ids(raw_layer_id_1_indexed: int) -> frozenset[int]:
    """Valid native cellID set (0-99) for one raw (1-indexed) HCAL layer."""
    if raw_layer_id_1_indexed == HCAL_LAYERS:
        return frozenset(range(100)) - HCAL_LAYER64_INVALID_NATIVE_IDS
    return frozenset(range(100))
