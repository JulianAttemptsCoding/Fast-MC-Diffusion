hcal_cell_statistics.csv and ecal_cell_centers.csv are the production geometry tables.

Source: a full-dataset (764,940 events, 1,328,832,592 HCAL hits) per-(layer,cell)
aggregation over the exact myTree ntuple this project trains on
(gs://asiop-zdc-1-zdc-reco-us-central1/data/myTree_20251117_765k_0to300GeV_neutron_All.root).
Loaded via zdc_fastmc.geometry.load_geometry_from_probe_tables, which is now the sole
production geometry loader (the synthetic triangular-lattice generator in geometry.py
remains test-only; the CSV-only loader that assumes a single fixed centroid per channel,
load_geometry_csv, is superseded by this because it cannot represent ganged channels).

hcal_cell_statistics.csv: one row per (layer, cell) in {1..64} x {-100, 0..99}. Columns
used: layer, cell, hits, x_mean/y_mean/z_mean (global frame, cm), x_std/y_std/z_std.
cell=-100 rows are the sentinel and are dropped by the loader. x_std/y_std beyond
1e-3 cm mark a channel as electronically ganged (sums two adjacent physical hex
tiles) -- see artifacts/audit/preflight_addendum_1.json for the full derivation and
why this resolves the "ganging map" blocker that was originally marked unrecoverable.
sha256: 3a685da7f6417eb5dba2995d7d993f8e51c6478f99c16f38c6221996133d4347

ecal_cell_centers.csv: one row per ECAL cell_id 0-399. Columns used: cell_id,
x_raw/y_raw/z_raw (global frame, mm).
sha256: acea3a13cfd1d1b033d2219d40416c90926ba20d69307e81ce071b6e0d5826e6

Both were independently cross-validated against the raw ROOT file directly (not
trusted at face value) before being adopted -- see artifacts/audit/preflight.json and
preflight_addendum_1.json for the verification evidence (pitch, layer count, channel
count, ganged-channel count all independently reproduced).
