# ZDC FastMC Proposal Repository

This repository is a rigorous implementation scaffold for a conditional generative fast Monte Carlo of neutron showers in a mixed LYSO ECAL and steel/scintillator HCAL ZDC.

**Decision:** the concept is defensible after reformulating the proposed “two edges” as two node-level probabilistic heads and adding a global layer-energy model, latent stochasticity, exact geometry, and locked Geant4 closure tests.

Read in this order:

1. `plan.md` — scientific and mathematical proposal.
2. `one_shot_prompt.md` — complete instruction for the coding agent.
3. `configs/` — fail-fast configuration templates.
4. `src/zdc_fastmc/` — typed scaffold.

The repository intentionally does not invent missing geometry tables, GCS paths, Geant4 metadata, or digitization definitions.

## Quick local check

```bash
python -m pip install -e ".[dev]"
make test
python scripts/validate_repo.py
```

## Required external inputs

Populate `data/geometry/` or set the corresponding GCS URIs with:

- ECAL channel table and ordering;
- HCAL layer/channel table;
- physical-tile membership for ganged channels when available;
- exact coordinates and geometry version;
- raw data manifest and Geant4 metadata.

Training must not start until the preflight gate in `one_shot_prompt.md` passes.

## Implemented loss and accuracy modules

The repository now includes a runnable PyTorch reference implementation rather than documentation alone:

- `losses.py`: profile NLL composition, class-balanced occupancy BCE, positive-energy log-normal NLL, KL regularization, auxiliary observable loss, and NaN/Inf guards.
- `evaluate.py`: conditional response and resolution closure, Wasserstein-1, KS, Jensen-Shannon divergence, bootstrap confidence intervals, cross-validated classifier two-sample AUC, and explicit acceptance gates.
- `model.py`: complete stochastic ECAL + 64-layer HCAL generation with exact output shapes and layer-64 masking.
- `tests/`: contract, physics, loss-gradient, stochasticity, and metric tests.

Run:

```bash
python -m pip install -e ".[dev]"
pytest
python scripts/validate_repo.py
python scripts/smoke_train.py
```

The implementation uses a conditional logistic-normal profile and log-normal positive-energy baseline. The plan specifies mixture-Dirichlet or conditional-flow upgrades, which must be accepted only if they improve locked validation fidelity.


## Final review materials

- `COMPUTE_DECISION.md` — staged go/no-go recommendation.
- `IMPLEMENTATION_STATUS.md` — exact implemented versus data-dependent scope.
- `PITCH_COLLEGE_STUDENTS_5MIN.md` — general-audience five-minute pitch.
- `PITCH_SUPERVISOR_5MIN.md` — supervisor compute-allocation pitch.
- `QA_REPORT_FINAL.md` — final executed QA and known limitations.
