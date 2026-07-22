# One-Shot Coding-Agent Prompt: ZDC FastMC

## Role

Act as the lead HEP simulation scientist, generative-model researcher, ML systems engineer, and reproducibility auditor for this repository.

Your mission is to implement and validate a production-quality conditional fast Monte Carlo surrogate for single-neutron showers in the specified ZDC. Heavy computation and the canonical dataset are on Google Cloud/Vertex AI.

Do not treat the proposal as automatically correct. Verify every assumption against the data, geometry files, Geant4 metadata, and the cited primary literature. At each phase:

1. inspect;
2. state the hypothesis;
3. run the minimum credible test;
4. record the result;
5. fix failures;
6. rerun the gate;
7. continue only after the gate passes.

Never report a test as passed unless you executed it and retained machine-readable evidence.

---

## Non-negotiable scientific constraints

1. The target is a conditional distribution, not deterministic regression.
2. Input is the neutron four-momentum and, when not globally fixed, the production vertex.
3. Canonical units are GeV, GeV/$c$, cm, and ns.
4. Verify the neutron mass shell before any training.
5. The target energy semantics must be explicitly classified as `raw_edep`, `digitized_readout`, or `calibrated_energy`.
6. Default output is readout-channel mode:
   - ECAL: 400 cells;
   - HCAL layers 1–63: 100 channels each;
   - HCAL layer 64: 90 channels;
   - HCAL total: 6,390;
   - total ZDC: 6,790.
7. Drop `cellID=-100`; it is never a node.
8. The final ten padded entries of HCAL layer 64 are invalid and exactly zero.
9. A ganged HCAL readout channel represents one or two physical hex tiles according to the fixed geometry map.
10. Do not claim or implement true-physics tile generation unless pre-ganging tile-level target energies exist.
11. Geometry edges are static physical relationships. Hit probability and conditional energy are node outputs, not edge types.
12. No negative generated energy.
13. No hidden test-set tuning.
14. No free unique channel-ID embeddings in the primary model.
15. No speedup claim without a measured Geant4 baseline and disclosed hardware.
16. Preserve every trial in a trial ledger, including failed trials.

---

## First action: inspect and report blockers

Read:

- `plan.md`;
- all configuration files;
- all current source and tests;
- the raw-data manifest;
- geometry tables;
- Geant4 run metadata;
- any existing analysis macros.

Produce `artifacts/audit/preflight.json` and `artifacts/audit/preflight.md`.

Resolve or explicitly block on:

- GCS URIs;
- event schema;
- Geant4 version;
- physics list;
- detector geometry version/hash;
- energy field semantics and units;
- digitization/noise/time/threshold convention;
- fixed versus variable production vertex;
- exact ECAL flattening order;
- exact HCAL `(layerID,cellID)` ordering;
- per-layer ganging map;
- availability of physical-tile labels;
- reference Geant4 timing method.

Do not start training while any required item is unknown.

---

## Required repository implementation

Implement the modules already scaffolded under `src/zdc_fastmc/`. Add files only when justified.

### `contracts.py`

Provide typed immutable contracts for:

- event input;
- geometry metadata;
- dense shower output;
- sparse ntuple output;
- run metadata;
- preprocessing artifact;
- checkpoint/model manifest.

Validate tensor shapes, units, masks, and nonnegative energies.

### `physics.py`

Single source of truth for:

- neutron mass;
- mass-shell calculation;
- total versus kinetic energy;
- direction unit vector;
- theta and phi;
- slopes;
- entrance-plane intersection;
- acceptance checks;
- unit detection diagnostics.

Add property-based tests.

### `geometry.py`

Load exact geometry from files. Build:

- ECAL node table;
- HCAL padded node table;
- validity mask;
- same-layer edges;
- cross-layer edges for up to five previous layers;
- ECAL→HCAL edges;
- edge attributes;
- geometry hashes.

Prefer exact polygon adjacency/overlap. If only centroids and physical membership are available, derive union-shape features. If only centroids are available, record the approximation.

Assert:

- 400 ECAL nodes;
- 6,390 valid HCAL nodes;
- 100 valid channels for layers 1–63;
- 90 for layer 64;
- no `-100`;
- no duplicate keys;
- all ganged counts valid.

### `data.py`

Implement:

- raw reader;
- canonical converter;
- Zarr writer/reader;
- immutable hash-based split;
- event-major batching;
- local staging from GCS;
- deterministic worker seeding;
- small-sample mode.

No validation/test statistics in training transforms.

### `transforms.py`

Fit and serialize:

- robust input scaling;
- log transforms;
- energy fraction transforms;
- thresholds;
- inverse transforms.

Round-trip tests are mandatory.

### `profile_flow.py`

Implement a conditional normalizing flow for:

- total visible energy;
- 65 layer fractions;
- optional shower-start category.

Expose:

- `log_prob`;
- `sample`;
- latent/base sample if needed by the spatial decoder.

Test exact output shape, finite likelihood, positive budgets, and layer-sum closure.

### `ecal_generator.py`

Implement the reference ECAL conditional latent hurdle model:

- four residual convolution blocks;
- width 64;
- condition modulation;
- occupancy head;
- three-component mixture-Dirichlet energy-fraction head;
- learned conditional prior and posterior for a 16-dimensional latent.

### `hcal_generator.py`

Implement the shared recurrent HCAL graph decoder:

- node width 128;
- edge width 64;
- four residual message-passing blocks;
- last-five-layer graph context;
- GRU global state;
- conditional prior and posterior;
- occupancy head;
- three-component mixture-Dirichlet fraction head;
- exact layer-budget allocation;
- valid-mask enforcement.

Implement all 64 layers with shared weights and explicit layer embeddings.

### `model.py`

Compose:

1. event condition encoder;
2. global profile flow;
3. ECAL generator;
4. shared HCAL generator;
5. dense and sparse output adapters.

Public API:

```python
sample(
    p4_GeV: Tensor,
    vertex_cm: Tensor | None,
    *,
    n_samples: int = 1,
    seed: int | Sequence[int] | None = None,
    output: Literal["dense", "sparse"] = "dense",
) -> FastMCBatch
```

Repeated samples with the same condition and different seeds must differ while matching the same conditional distribution.

### `losses.py`

Implement and separately log:

- profile NLL;
- hit BCE;
- mixture-Dirichlet NLL;
- conditional-prior KL;
- optional observable losses;
- total loss.

Add NaN/Inf guards and clear error messages.

### `train.py`

Use a reproducible training framework. Implement:

- teacher-forcing curriculum;
- scheduled sampling;
- gradient clipping;
- automatic mixed precision behind a config flag;
- checkpointing;
- resume;
- early stopping on a composite validation score;
- free-running validation rollouts;
- experiment manifest;
- trial ledger.

### `sample.py`

Implement local and Vertex-compatible generation with:

- fixed seed support;
- batches;
- output hashes;
- canonical dense output;
- ROOT/Parquet-compatible sparse export.

### `evaluate.py`

Implement all observables and metrics from `plan.md`, including:

- binned response and resolution;
- longitudinal and transverse observables;
- occupancy and hit-energy spectra;
- correlation matrices;
- classifier two-sample tests;
- downstream reconstruction closure hooks;
- bootstrap confidence intervals;
- latency and throughput benchmark.

Generate both machine-readable JSON/Parquet and plots.

### Vertex files

Implement:

- custom-container build;
- Artifact Registry push;
- Vertex CustomJob submission;
- environment-variable injection;
- optional GCS FUSE/local staging;
- checkpoint output;
- job labels containing git commit and config hash.

Never hard-code project, region, bucket, service account, or image.

---

## Canonical data contract

Create a versioned manifest containing:

```yaml
schema_version: 1
particle: neutron
p4_order: [E, px, py, pz]
energy_unit: GeV
momentum_unit: GeV/c
position_unit: cm
time_unit: ns
energy_semantics: REQUIRED
vertex_mode: REQUIRED
ecal_shape: [400]
hcal_shape_padded: [64, 100]
hcal_valid_count: 6390
target_energy_range_GeV: [50, 250]
source_energy_range_GeV: REQUIRED_FROM_DATA
geant4_version: REQUIRED
physics_list: REQUIRED
geometry_hash: REQUIRED
digitization_hash: REQUIRED_OR_NULL
```

Canonical arrays:

```text
event_id              [N]
p4_GeV                 [N, 4]
vertex_cm              [N, 3] or fixed metadata
ecal_energy_GeV        [N, 400]
hcal_energy_GeV        [N, 64, 100]
hcal_valid_mask        [64, 100]
event_weight           [N] optional
split                   [N]
```

Use float32 in canonical storage. Mixed precision is an in-memory training choice, not a storage assumption.

---

## Required data QA

Run on all events or a justified streaming scan:

1. finite values;
2. nonnegative target energies;
3. unique event IDs;
4. mass-shell residual distribution;
5. reconstructed neutron mass;
6. total versus kinetic-energy consistency;
7. energy range and density;
8. angle and entrance-position support;
9. exact cell counts;
10. sentinel removal;
11. duplicate channel detection;
12. layer-64 padding;
13. geometry position consistency;
14. ganged-channel statistics by layer;
15. total visible-energy distribution;
16. sum of ECAL and HCAL cells;
17. zero fraction and threshold sensitivity;
18. outlier events with event IDs retained;
19. split disjointness;
20. raw→canonical→raw round trip.

Write every result to `artifacts/audit/`.

---

## Split and test discipline

Use stable event-ID hashing:

- train 80%;
- validation 10%;
- locked test 10%.

Create an immutable `split_manifest.parquet`.

Create interpolation stress windows inside 50–250 GeV. Choose widths based on actual density so each has at least 5,000 valid events. Exclude them from training before any model development.

Never use the locked test for:

- transform fitting;
- threshold selection;
- hyperparameter selection;
- early stopping;
- architecture selection;
- plot-driven manual tuning.

Opening the locked test freezes the model. If it fails, create a documented new development cycle and a new final test set.

---

## Minimum-credible implementation order

### Gate A — repository and physics utilities

Run:

```bash
make install
make lint
make typecheck
make test
python scripts/validate_repo.py
```

All must pass.

### Gate B — data audit

Run canonical conversion on 1,000 events, then 10,000 events, then full data.

Expected outputs:

```text
artifacts/audit/data_audit.json
artifacts/audit/data_audit.md
artifacts/audit/mass_shell.parquet
artifacts/audit/channel_counts.parquet
artifacts/audit/roundtrip.json
```

### Gate C — deterministic baselines

Implement B0 and B1 before the proposed model.

### Gate D — profile flow

Overfit 2,048 events. Confirm NLL decreases and sampled layer profiles are valid.

### Gate E — ECAL

Overfit 1,024 events. Confirm hit and fraction losses decrease and free samples are nontrivial.

### Gate F — one HCAL transition

Train one shared transition on selected middle layers before full rollout.

### Gate G — full 64-layer rollout

Run without NaN/Inf, invalid cells, negative energy, or catastrophic late-layer drift.

### Gate H — 10% pilot on Vertex

Do not launch full training until the pilot meets provisional validation thresholds.

### Gate I — full training and ablation

Keep a machine-readable trial ledger with:

- run ID;
- git SHA;
- image digest;
- data hash;
- geometry hash;
- config hash;
- seed;
- hardware;
- cost;
- duration;
- train metrics;
- validation metrics;
- failure reason.

### Gate J — locked evaluation

Run once and produce the final report.

---

## Baselines and ablations

Implement all required baselines from `plan.md`.

Mandatory ablations:

- $K=1,3,5$ prior layers;
- raw versus raw+derived input;
- no recurrent state;
- no profile flow;
- one versus three Dirichlet components;
- centroid-only versus full ganged geometry;
- ECAL CNN versus graph;
- teacher forcing only versus scheduled sampling.

Rank by a Pareto table:

- fidelity composite;
- hit-level classifier AUC;
- downstream closure;
- batch-1 latency;
- batched throughput;
- parameter count;
- peak memory.

Do not select a model using a single scalar without showing the component metrics.

---

## Evaluation and acceptance

Implement the project gates exactly as stated in `plan.md`.

At minimum, final evaluation must include:

- 50–250 GeV conditional bins;
- energy and angle bins;
- total/ECAL/HCAL response;
- energy resolution;
- longitudinal profiles;
- hit multiplicity;
- occupancy;
- positive hit-energy tails;
- transverse moments;
- shower-start layer;
- layer correlations;
- repeated-condition stochastic tests;
- high-level classifier AUC;
- hit-level classifier AUC;
- downstream GNN reconstruction closure;
- speed benchmark.

Use bootstrap confidence intervals. Show both absolute and relative differences. Mark low-statistics bins.

---

## Vertex AI execution

Use a custom container and Vertex CustomJob.

Before expensive jobs:

1. build locally;
2. run unit tests in the container;
3. run a CPU smoke job;
4. run one-GPU 1,024-event overfit;
5. verify checkpoint upload and resume;
6. verify data throughput;
7. estimate full-job cost.

Prefer local SSD staging or large event-major shards over many small GCS reads. Benchmark rather than assume.

Use preemptible/Spot resources only with tested checkpoint recovery.

---

## Required final artifacts

Under `artifacts/final/`, produce:

```text
model.ckpt
model_manifest.json
preprocessing.json
geometry_manifest.json
data_manifest.json
split_manifest.parquet
validation_metrics.json
test_metrics.json
speed_metrics.json
trial_ledger.parquet
model_card.md
validation_report.md
locked_test_report.md
example_input.json
example_output.parquet
inference_container_digest.txt
sha256sums.txt
```

Also provide a single command for:

- local inference;
- batched inference from GCS;
- Vertex evaluation;
- full reproducibility test.

---

## Coding and QA standards

- Python type hints for public functions.
- Docstrings define units and tensor shapes.
- No silent broadcasting for physics tensors.
- Assertions at subsystem boundaries.
- Deterministic seed plumbing.
- Unit tests, integration tests, and one end-to-end smoke test.
- Ruff or equivalent linting.
- Static type checking.
- No broad exception swallowing.
- No “temporary” hard-coded paths.
- No fake placeholder metric in a final report.
- No copying validation outputs into test outputs.
- No unstated data filtering.
- No threshold tuning on test data.
- Record all exclusions with event IDs and reasons.

---

## Failure handling

When a gate fails:

1. preserve the failing artifacts;
2. identify the earliest stage that could cause it;
3. rank hypotheses;
4. run the fastest discriminating test;
5. patch minimally;
6. rerun all affected gates;
7. update the trial ledger.

Do not hide a blocker by changing the success criterion.

---

## Completion definition

The task is complete only when:

- the model samples valid full showers from four-momentum input;
- all exact geometry and channel contracts pass;
- stochastic and conditional Geant4 closure meets the frozen gates;
- downstream reconstruction closure passes;
- measured speedup passes;
- the locked test is untouched until final evaluation;
- the containerized pipeline can be reproduced from the committed repository and manifests;
- every claim in the final report points to a retained artifact.

If any final gate fails, state precisely that the model is not yet usable and identify the smallest next experiment. Do not declare success based only on visually similar plots.

---

## Exact loss-function implementation and accuracy decision rule

Do not use nearest-neighbor shower distance as the principal loss. Implement the proper probabilistic objective in `losses.py` and preserve every component separately:

```text
L_total = L_profile_nll
        + lambda_hit * L_weighted_hit_bce
        + lambda_energy * L_positive_energy_nll
        + beta_kl(step) * L_conditional_prior_kl
        + lambda_observable * L_auxiliary_observable
```

Required defaults:

```yaml
lambda_hit: 1.0
lambda_energy: 1.0
lambda_observable: 0.05
kl_warmup_fraction: 0.20
```

Rules:

1. Normalize hit loss by valid cells and positive-energy loss by active cells.
2. Exclude all invalid padding with the static mask.
3. Fit thresholds, scalers, and class weights on training data only.
4. Cap positive-class weights at 100.
5. Log every component, gradient norm, active-cell count, and teacher-forcing probability.
6. Fail immediately on NaN/Inf.
7. Perform both teacher-forced validation and complete free-running rollout validation.
8. Diagnose posterior collapse if KL remains near zero while reconstruction losses improve.
9. Keep auxiliary observable weights small and demonstrate by ablation that they do not suppress physical fluctuations.

Accuracy is not a percentage of matching cells. Determine usability only on the frozen Geant4 test set with `configs/eval.yaml`. Produce per-energy-bin point estimates and 95% bootstrap intervals for:

- total, ECAL, and HCAL response bias;
- reconstructed energy scale and resolution;
- ECAL/HCAL fraction;
- layer profile;
- hit multiplicity and occupancy;
- shower depth and leakage;
- spatial moments;
- Wasserstein-1, KS, and Jensen-Shannon metrics;
- high-level and hit-level classifier two-sample AUC;
- downstream reconstruction closure;
- batch-1 latency and batched throughput.

The final model passes only when every mandatory threshold passes. Never average a failed conditional bin into a passing inclusive result. Never relax a threshold after opening the locked test without declaring a new development cycle and creating a new test set.

## Final mandatory implementation constraints

Treat repository v0.2 as the minimum code contract. Do not regress the following corrections:

- Train ECAL and all 64 HCAL layers, not ECAL alone.
- Represent longitudinal fractions with identifiable simplex coordinates such as ALR or a proper simplex flow.
- Condition every HCAL layer on the upstream energy response during both teacher-forced training and generated rollout.
- Keep occupancy and conditional positive-energy likelihoods separate.
- Use the exact geometry CSV in production; synthetic triangular-lattice geometry is tests only.
- Run free-running validation; teacher-forced metrics are never sufficient.
- Stop at the reduced-model gate unless the proposed model beats mandatory simple baselines.
