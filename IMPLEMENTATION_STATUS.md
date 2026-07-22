# Implementation Status

Updated 2026-07-16 after wiring the pipeline to the real 765k-event dataset and
closing the model-architecture gaps flagged in the original QA pass.

## Implemented and executable

- Exact tensor contracts for 400 ECAL and 64x100 padded HCAL outputs.
- Layer-64 validity mask and zero-padding enforcement, from data-derived geometry
  (native cellID {0,10,...,90} are the true invalid layer-64 slots, not the trailing
  ten -- see `artifacts/audit/preflight_addendum_1.json`).
- Real raw-ROOT reader and canonical converter (`data.py`) against the actual myTree
  schema (branch mapping, frame transform, unit conversion, sentinel drop, duplicate
  hit summation), fully vectorized.
- Geometry derived from full-dataset per-channel probe tables (`geometry.py:
  load_geometry_from_probe_tables`), including the electronically-ganged-channel flag
  and second spatial moments (~37.6% of HCAL channels, 2,400/6,390, confirmed) --
  resolves the "ganging map unrecoverable" conclusion from the first preflight pass.
- Neutron four-momentum derived features and mass-shell QA, verified against the real
  data (median relative residual ~6e-8 at float32 canonical precision).
- Correct additive-log-ratio logistic-normal longitudinal profile model.
- ECAL residual CNN with occupancy head and a K=3-component mixture-Dirichlet
  energy-fraction head (replaces the earlier log-normal baseline).
- Weight-shared recurrent HCAL graph generator with edge-conditioned message passing
  (edge width 64, features derived from geometry: dx, dy, distance -- not plain binary
  adjacency) and the same mixture-Dirichlet fraction head.
- Explicit previous-layer energy conditioning.
- Learned conditional latent prior/posterior (VAE) per layer for both ECAL and HCAL,
  with a KL(q||p) term and warmup schedule wired into the loss and training loop --
  the earlier version sampled a fixed standard-normal latent with no posterior and no
  KL term at all.
- Stochastic Bernoulli occupancy and conditional mixture-Dirichlet positive-energy
  sampling.
- Exact per-layer energy-budget normalization.
- Teacher-forced training across ECAL and all 64 HCAL layers.
- NPZ dataset contract and training CLI.
- Conditional distribution metrics, bootstrap intervals, and classifier two-sample AUC.
- Split manifest (hash-based, 80/10/10) built for the full 764,940-event file, with
  three interpolation stress windows (80/140/220 GeV, ~12,400-12,900 events each)
  excluded from the training pool.
- Containerized (Docker + Cloud Build), pushed to Artifact Registry, and run on real
  Vertex AI CustomJobs against the actual GCS data: geometry-build job succeeded with
  a geometry hash matching the local run exactly; full-dataset (764,940-event) Gate B
  data audit submitted and running directly against GCS (no local download).
- Unit and end-to-end smoke tests, including dedicated tests for the mixture-Dirichlet
  distribution (sampling, log-prob correctness against `torch.distributions.Dirichlet`
  for the K=1 case, gradient flow) and the KL/prior-posterior mechanism.

## Deliberately not claimed complete without further work

- A trained checkpoint (no training run has started; still at Gate B/C).
- Final hyperparameters.
- Geant4 version, physics list, production cuts -- confirmed genuinely absent from the
  ROOT file itself; require the user/supervisor or accompanying documentation.
- Exact per-tile pairing for true-physics tile mode (readout-mode ganged-channel
  detection is resolved; which two specific physical tiles compose a ganged channel is
  not, and isn't needed for the supported readout-mode target).
- Full ablation suite (K=1,3,5 previous layers, teacher-forcing vs. scheduled sampling,
  ECAL CNN vs. graph, etc.).
- Verified scientific accuracy or speedup -- requires a completed training run and the
  locked-test evaluation, neither of which has happened yet.
- Downstream reconstruction closure pipeline (plan.md 13.3) -- a reconstruction model
  exists in a separate, unrelated local project (different codebase, not committed
  here) but has not been adopted; building or freezing one for this project's closure
  test is still open.
