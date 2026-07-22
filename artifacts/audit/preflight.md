# Preflight Audit -- ZDC FastMC

Generated 2026-07-16. Machine-readable evidence: `artifacts/audit/preflight.json`.

## Gate A (repo + physics utilities): PASS

`install` / `lint` / `typecheck` / `test` / `validate_repo` / `smoke_train` all pass under Python 3.13.1.
One lint fix applied (ambiguous variable name in `geometry.py`; ruff config deprecation also cleaned up in `pyproject.toml`). 8/8 unit tests, mypy clean on 15 files.

## Data access

File is 23.3 GiB at `gs://asiop-zdc-1-zdc-reco-us-central1/data/myTree_20251117_765k_0to300GeV_neutron_All.root`. Local disk only had 9.1 GB free, so it was **not downloaded** -- inspected via remote streaming (`uproot` + `gcsfs`) directly against GCS. 764,940 entries in `myTree`.

## Resolved via direct inspection (see preflight.json for full evidence)

- **Event schema**: 39 branches fully enumerated. Single primary neutron (PDG 2112) per event. No `event_id` branch -- must use TTree entry index.
- **Vertex mode**: fixed (std ~1e-13 across the whole file span, i.e. floating-point noise only).
- **Truth energy semantics**: total energy (mass-shell residual ~1e-12 relative).
- **Cell-hit energy semantics**: `raw_edep` -- continuous, unquantized values down to ~1e-13 GeV (float noise, not ADC steps), and sampling fraction (visible/incident) of only ~2-3% mean / ~1.85% median, consistent with raw active-material deposit in a sampling calorimeter, not calibrated energy.
- **Position units/frame**: raw mm in a global frame; a fixed origin+rotation transforms to local ECAL/HCAL coordinates. Independently re-derived and cross-checked against embedded ROOT histogram axis ranges -- footprints land where they should (ECAL ~60x60cm face, HCAL ~65x60x163cm volume).
- **Geometry table**: not a separate file (none exists), but **derivable from the data itself** -- for a fixed (layerID, cellID), position is exactly constant (std=0.0) across thousands of hits. Confirmed at 3 independent channels.
- **ECAL channels**: exactly 400, cellID 0-399, sentinel `-100` never appears in ECAL.
- **HCAL channels, layers 1-63**: exactly 100 valid + sentinel -100, matches spec.
- **HCAL channels, layer 64**: exactly 90 valid -- but the missing 10 are `{0,10,20,...,90}` (every multiple of 10), **not** the trailing slots [90-99] as the simplified spec description suggested. Needs an explicit per-layer remap table, confirmed deterministic over 15,000 events.
- **HCAL layer indexing**: raw `hcal_LayerID` is 1-64 (not 0-63) -- canonical index = raw - 1.
- **Sentinel `-100` semantics**: appears in every layer checked (not just layer 64), at ~1.6% of entries, and **carries real nonzero energy** (mean 0.6 MeV, max 0.42 GeV per entry in sample). Dropping it per the mandatory contract means our canonical target will systematically undercount total deposited energy relative to the file's own precomputed `energySum_hcal`/`energySum_ZDC` branches (which include it). Magnitude needs precise quantification at full-data scale in Gate B, but is not yet proven negligible in the tail.
- **Ganging/tile labels**: confirmed **absent** from the raw ntuple -- readout-mode-only is now a data-driven conclusion, not a default assumption.

## Still blocked -- cannot proceed to training

- **Geant4 version** -- not in the ROOT file anywhere (checked file/tree/object titles). Needs the user/supervisor.
- **Physics list** -- same; FTFP_BERT is plausible but unconfirmed.
- **Production cuts / random-seed provenance** -- same.
- **Exact ganging map** (which readout channels represent 1 vs 2 physical tiles) -- not derivable from readout-level data at all; needs external documentation.
- **Reference Geant4 timing benchmark** -- not run yet, required before any speedup claim.
- **Hit threshold convention** -- raw_edep is confirmed, but the exact hurdle threshold tau still needs an explicit, justified choice (not a guess).

## Important discovery: unrelated pre-existing pipeline in the same GCS bucket

`gs://.../runs/full-cpu-20260710-finalfix/` already contains a **completed, separate** pipeline -- NOT part of this repo, and NOT the FastMC generative model from `plan.md`. It's an inverse **reconstruction regressor** (predicts truth 4-momentum from hit features; champion is a ridge model with ~27% energy resolution). Its own locked test was already opened and evaluated on 2026-07-10, but this is self-contained to its own model selection and does **not** touch or compromise the FastMC generative model's locked test (which hasn't been trained yet).

Its source code is **not present anywhere in this repository** and can't be verified against this project's QA gates -- it should not be treated as satisfying any deliverable here. Its schema/geometry findings were independently re-verified against the raw file directly rather than trusted at face value; its trained models should not be adopted as the frozen "downstream reconstruction closure" tool required by `plan.md` section 13.3 without committed, reviewable source.

## Recommendation

**NO-GO for training or Gate B model work** until Geant4 version, physics list, and the ganging map are supplied or explicitly waived.

**Not blocked, safe to do next**: implement the real ROOT->canonical converter and data-derived geometry loader against the now-fully-characterized schema, and run the Gate-B data QA (1,000 -> 10,000 -> full events) that the plan mandates. None of that requires the blocked items.
