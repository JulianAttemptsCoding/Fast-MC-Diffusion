# Final QA Report

## Verdict

**Repository implementation: PASS as an executable research baseline.**

**Scientific FastMC validation: NOT YET CLAIMED.** It requires the real 765k-event dataset, exact geometry/ganging tables, frozen Geant4 configuration, and locked test evaluation.

## Material defects found and fixed

1. The prior training path optimized ECAL but did not train all HCAL layers.
   - Fixed: full teacher-forced ECAL + 64-layer HCAL likelihood path.
2. The prior profile likelihood logged all 65 fractions independently.
   - Fixed: additive-log-ratio coordinates for a valid 65-component simplex model.
3. HCAL generation did not consume actual upstream deposited energy.
   - Fixed: previous-layer energy is an explicit node input during training and rollout.
4. Positive-energy heads did not predict a learned uncertainty.
   - Fixed: separate log-mean and log-scale outputs for conditional log-normal energy.
5. Synthetic HCAL topology was rectangular Manhattan adjacency.
   - Fixed: triangular-lattice coordinates with six-neighbor hexagonal topology.
6. Production geometry had no strict loader.
   - Fixed: CSV loader with shape, mask, symmetry, self-edge, and channel-count checks.

## Executed checks

- `pytest`: 8 tests passed.
- Repository required-file validation: passed.
- Python bytecode compilation: passed.
- End-to-end training smoke step: passed with finite gradients through ECAL and HCAL.
- Full 64-layer sampling contract: covered by tests.
- Stochasticity across random seeds: covered by tests.
- Layer-64 invalid slots forced to exact zero: covered by contracts/tests.
- Synthetic interior HCAL maximum degree equals six: covered by tests.

## Environment note

CPU tests required `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in this container because unrestricted thread oversubscription caused extreme slowdown. This is a test-environment performance issue, not a model correctness failure. Vertex jobs should set and benchmark thread counts explicitly.

## Lint status

The source compiled successfully. Ruff was not installed in the active runtime, so the external Ruff command could not be executed in this final pass. Ruff remains declared in the development dependencies and CI workflow.

## Smoke-loss interpretation

The smoke script uses synthetic random cell energies. Its large loss magnitude is expected and has no physics meaning. The smoke gate proves only that all loss components are finite and gradients propagate. Convergence and accuracy must be measured on canonical Geant4 data.

## Remaining hard blockers before scientific training

- Exact ROOT/ntuple schema and canonical conversion.
- Exact channel centroid and ganging tables.
- Definition of “deposited” versus digitized/readout energy.
- Readout thresholds, calibration, saturation, noise, and zero suppression.
- Fixed or eventwise production vertex and impact-point semantics.
- Geant4 version, physics list, production cuts, material geometry, and random-seed provenance.
- Leakage-safe event IDs and frozen train/validation/test split.
- Geant4 timing benchmark on documented hardware.
