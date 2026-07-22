# ZDC Fast Monte Carlo: Physics-Conditioned Layerwise Hurdle Graph Generator

## Decision

**Defensible proposal: YES, with mandatory corrections to the original wording and architecture.**

The core idea is valid: learn the conditional distribution of a neutron-induced calorimeter shower from the incident four-momentum and generate the detector response sequentially through detector depth. The model should not be described as having “two edges between every pair of cells.” Geometry and transport relationships are represented by graph edges. The two stochastic quantities are **node-level outputs**:

1. a probability that a readout cell is active above a defined threshold; and  
2. a conditional distribution for the positive energy in that cell given that it is active.

The recommended model is a **physics-conditioned, layerwise, zero-inflated graph generator** with:

- a low-dimensional generator for total visible energy and per-layer energy budgets;
- an ECAL generator for the 20×20 crystal plane;
- one shared recurrent HCAL graph generator applied across all 64 layers;
- exact detector geometry and ganged-channel metadata;
- conditional latent variables so repeated calls with the same four-momentum produce statistically different showers;
- explicit closure tests against Geant4, including downstream ZDC reconstruction metrics;
- a speed–fidelity comparison against simpler and stronger baselines.

This is technically feasible with 765,000 events, but usable accuracy is not guaranteed by architecture alone. It must be established by locked acceptance gates.

---

## 1. Scientific objective

Construct a fast surrogate for the Geant4 response of the specified ZDC to a **single incident neutron** in the target range:

- target incident energy: 50–250 GeV;
- available training support: nominally 0–300 GeV;
- conditioning input: neutron four-momentum, plus the production vertex if it is not fixed by the event generator;
- generated output: all ECAL and HCAL cell energies in the same convention and channelization as the reference ntuple.

The object to learn is not a deterministic function. It is a conditional probability distribution:

$$
p_{\mathrm{G4}}(\mathbf{Y}\mid \mathbf{x},\mathcal{G}),
$$

where:

- $\mathbf{x}$ is the incident-particle condition;
- $\mathcal{G}$ is the fixed detector geometry and readout graph;
- $\mathbf{Y}$ is one complete calorimeter shower.

The fast simulator samples

$$
\widehat{\mathbf{Y}} \sim p_\theta(\mathbf{Y}\mid \mathbf{x},\mathcal{G}),
$$

with trainable parameters $\theta$.

The scientific requirement is distributional closure, not event-by-event reproduction. For one fixed input four-momentum, there is no unique “correct” shower. The model must reproduce the ensemble distribution of Geant4 showers.

---

## 2. Detector and output definition

### 2.1 ECAL

The ECAL is represented as one front readout plane:

- material: LYSO crystal with SiPM readout;
- grid: 20×20;
- cell dimensions: 3×3×7 cm;
- face: 60×60 cm;
- depth: approximately 6.5 radiation lengths;
- number of output channels: $N_{\mathrm{ECAL}}=400$.

The canonical ECAL tensor is:

$$
\mathbf{E}^{\mathrm{ECAL}}\in \mathbb{R}_{\ge 0}^{20\times20}.
$$

The flattened representation has shape `(400,)`, with ordering stored explicitly in the geometry file. The code must never infer flattening order from array position alone.

### 2.2 HCAL readout mode

The default and scientifically identifiable target is **ntuple/readout mode**:

- 64 longitudinal layers;
- layers 1–63: exactly 100 published `cellID` slots per layer;
- layer 64: exactly 90 published `cellID` slots;
- `cellID=-100`: nonphysical sentinel, always removed;
- total HCAL output channels:

$$
N_{\mathrm{HCAL}}=63(100)+90=6390.
$$

The padded canonical tensor is:

$$
\mathbf{E}^{\mathrm{HCAL}}\in \mathbb{R}_{\ge0}^{64\times100},
$$

with a static Boolean validity mask $\mathbf{M}^{\mathrm{HCAL}}$. The final ten entries in layer 64 are invalid padding and must always remain zero.

The exact unpadded output contains 6,390 values. The complete ZDC readout output contains:

$$
N_{\mathrm{ZDC}}=400+6390=6790
$$

cell energies per event.

### 2.3 HCAL geometry

The HCAL physical tiles are regular hexagonal prisms on a triangular lattice. The supplied geometry constants are:

- flat-to-flat pitch: 5.4213 cm;
- long diagonal: 6.2603 cm;
- edge length: 3.1301 cm;
- apothem: 2.7107 cm;
- layer pitch: 2.49 cm under the contiguous-stack approximation;
- six equidistant in-plane neighbors for an interior physical tile.

Approximately 38% of readout IDs represent two adjacent physical tiles ganged into one electronics channel. The gang pattern changes with layer. The model must therefore carry, for every readout channel:

- layer ID;
- published cell ID;
- readout centroid;
- number of physical tiles represented, normally 1 or 2;
- total active area;
- polygon or physical-tile membership when available;
- second spatial moments of the union shape;
- boundary flags;
- exact in-layer neighbors;
- exact cross-layer overlap or nearest-neighbor relationships.

A ganged channel is not treated as an ordinary single hexagon at its centroid unless the raw geometry contains no better information. If only a centroid and ganged count are available, that is an explicit approximation recorded in the model card.

### 2.4 True-physics tile mode

The physical tile count varies by layer, approximately 120–149. A true-tile simulator is **not identifiable from channel-summed labels alone**. If the training target contains only ganged readout energies, infinitely many physical-tile energy configurations map to the same readout channel.

Therefore:

- readout mode is supported with the supplied data;
- true-physics tile mode is supported only if per-physical-tile Geant4 energy labels are available before ganging;
- the coding agent must fail loudly rather than invent an unobservable split of a ganged channel.

If physical-tile labels become available, the electronics mapping is a fixed sparse aggregation matrix:

$$
\mathbf{e}^{\mathrm{readout}}_\ell =
\mathbf{A}_\ell\mathbf{e}^{\mathrm{tile}}_\ell,
$$

where $\mathbf{A}_\ell$ contains zeros and ones indicating which physical tiles feed each readout channel.

---

## 3. What Geant4 is emulating

Geant4 transports the primary neutron and all generated secondary particles through the detailed detector geometry. For each track and step, it selects physical processes using cross sections and interaction lengths, samples final states, creates secondary particles, continues their transport, and records energy deposited in sensitive volumes.

For an FTFP_BERT reference simulation:

- the hadronic component includes elastic, inelastic, and capture processes;
- the Bertini cascade covers the lower-energy part of the inelastic model range;
- the Fritiof string model covers high-energy hadron–nucleus interactions;
- the Precompound/de-excitation machinery handles excited nuclear remnants;
- electromagnetic processes transport charged secondaries and photons;
- sensitive-detector scoring accumulates step-level energy deposits into detector cells.

At 50–250 GeV, the primary neutron starts well inside the FTF high-energy applicability range, but the shower contains many lower-energy secondaries. The final cell pattern is consequently controlled by both high-energy and low-energy processes.

The proposed model does **not** reproduce individual microscopic interactions or secondary-particle histories. It emulates the marginal detector-response distribution after those processes have been integrated out:

$$
p(\text{cell energies}\mid \text{incident neutron},\text{fixed detector and simulation configuration}).
$$

The surrogate is valid only for the domain represented by the training data:

- neutron species;
- detector geometry and material configuration;
- Geant4 version;
- physics list and settings;
- digitization, threshold, time-window, noise, and calibration convention;
- incident-energy, angle, vertex, and impact-position support.

A change in any of these may require retraining or a dedicated transfer study.

---

## 4. Required correction to the original concept

### 4.1 What remains

The following parts of the original idea are retained:

- depth-ordered generation;
- conditioning each layer on earlier detector response;
- conditioning on raw and derived four-momentum features;
- explicit stochastic occupancy;
- explicit conditional positive-energy generation;
- use of GNNs for irregular HCAL geometry;
- use of CNN-like local inductive bias for the regular ECAL grid.

### 4.2 What changes

The phrase “two connections between each node” is replaced by two **output heads per node**.

Graph edges encode physical relationships:

- same-layer geometric adjacency;
- cross-layer overlap or proximity;
- relative displacement;
- longitudinal separation;
- cell-shape and overlap information.

For cell $i$ in layer $\ell$, the decoder produces:

$$
\pi_{\ell i}=P(H_{\ell i}=1\mid \mathbf{c}_\ell),
$$

and a conditional distribution:

$$
p(E_{\ell i}\mid H_{\ell i}=1,\mathbf{c}_\ell).
$$

Here $H_{\ell i}$ is a hit/active indicator and $\mathbf{c}_\ell$ is the full layer context.

This is a standard hurdle or zero-inflated construction. It separates the very large point mass at zero from the continuous positive-energy distribution.

### 4.3 Why the previous layer alone may be insufficient

A strict first-order factorization,

$$
p(\mathbf{Y}_\ell\mid\mathbf{Y}_{\ell-1},\mathbf{x}),
$$

is feasible but may lose longer-range shower information. Layer-to-layer calorimeter models in the literature condition on several preceding layers, while inductive single-previous-layer models trade expressiveness for efficiency.

The reference design uses the last $K=5$ layers:

$$
p(\mathbf{Y}_\ell\mid
\mathbf{Y}_{\max(0,\ell-K):\ell-1},\mathbf{x},\mathcal{G}).
$$

A mandatory ablation compares $K\in\{1,3,5\}$. The final value is selected on the locked validation Pareto frontier of fidelity versus latency. The production default remains $K=5$ unless the ablation proves a smaller context statistically equivalent.

---

## 5. Exact input contract

### 5.1 Raw input

For event $n$, the primary input is:

$$
\mathbf{p}_n^\mu=(E_n,p_{x,n},p_{y,n},p_{z,n}).
$$

Canonical units:

- $E$: GeV;
- $p_x,p_y,p_z$: GeV/$c$;
- positions: cm;
- time, if present: ns.

The implementation uses natural units $c=1$. The mass-shell identity is:

$$
E^2=p_x^2+p_y^2+p_z^2+m_n^2,
$$

where:

$$
m_n=0.93956542052\ \mathrm{GeV}.
$$

The corresponding dimensional expression is:

$$
E^2=p^2c^2+m_n^2c^4.
$$

The data audit must calculate:

$$
m_{\mathrm{reco}}^2=E^2-\lVert\mathbf{p}\rVert^2
$$

and verify consistency with the neutron mass. A mismatch usually indicates mixed MeV/GeV units, kinetic energy stored as total energy, or a non-on-shell generator convention.

### 5.2 Vertex requirement

A four-momentum specifies direction but not a unique entrance point unless the production point is fixed. The preferred input contract is:

$$
\mathbf{x}_{\mathrm{raw}}=
(E,p_x,p_y,p_z,x_v,y_v,z_v).
$$

If all events use a fixed generator vertex, the vertex is stored once in the dataset metadata and is not repeated per event.

For a detector front plane at $z=z_f$, with $p_z\ne0$:

$$
t_f=\frac{z_f-z_v}{p_z},
$$

$$
x_f=x_v+t_fp_x,\qquad
y_f=y_v+t_fp_y.
$$

If the vertex varies but is absent from the data, the impact position cannot be reconstructed from the four-momentum alone. That is a hard data-contract failure.

### 5.3 Derived event features

The event condition encoder receives the raw values and the following deterministic features:

$$
p=\sqrt{p_x^2+p_y^2+p_z^2},
$$

$$
T=E-m_n,
$$

$$
\beta=\frac{p}{E},
\qquad
\gamma=\frac{E}{m_n},
$$

$$
\hat{\mathbf{u}}=
\frac{(p_x,p_y,p_z)}{p},
$$

$$
\theta=\operatorname{atan2}
\left(\sqrt{p_x^2+p_y^2},p_z\right),
$$

$$
\phi=\operatorname{atan2}(p_y,p_x),
$$

$$
t_x=\frac{p_x}{p_z},
\qquad
t_y=\frac{p_y}{p_z},
$$

plus:

- $\log E$;
- $\log T$ when $T>0$;
- entrance coordinates $(x_f,y_f)$;
- normalized distance from the entrance point to each detector boundary;
- an in-acceptance Boolean;
- optionally the exact event weight if the training distribution is reweighted.

Angles must be represented with periodic features:

$$
(\sin\phi,\cos\phi),
$$

not $\phi$ alone.

The event encoder may receive redundant deterministic features because they provide useful coordinate systems, but every feature must be computed in one audited function. No derived feature may be calculated independently in multiple data loaders.

### 5.4 Input normalization

Continuous inputs use robust training-set statistics:

$$
\widetilde{x}_j=
\frac{x_j-\operatorname{median}(x_j)}
{\operatorname{IQR}(x_j)+\epsilon}.
$$

Positive energy-like features may first use `log1p`. All transform parameters are fitted on the training split only and stored in a versioned preprocessing artifact.

---

## 6. Exact output contract

### 6.1 Dense model output

For batch size $B$:

- `ecal_energy_GeV`: float tensor `[B, 20, 20]`;
- `hcal_energy_GeV`: float tensor `[B, 64, 100]`;
- `hcal_valid_mask`: static Boolean tensor `[64, 100]`;
- `event_id` or generated sample ID;
- `seed`;
- `model_sha256`;
- `geometry_sha256`;
- `preprocessing_sha256`.

Constraints:

- all valid energies are finite and nonnegative;
- all invalid padded HCAL entries are exactly zero;
- no sentinel `cellID=-100` appears;
- output ordering is defined by immutable geometry tables.

### 6.2 Sparse ntuple-compatible output

An export adapter emits:

- event ID;
- subsystem;
- layer ID;
- cell ID;
- energy in the exact target convention;
- optional time only if time was present in the target and modeled.

Only cells above the configured output threshold are written. The threshold is part of the model contract.

### 6.3 Energy semantics

The field called “energy” must be identified before training as one of:

1. `raw_edep`: Geant4 energy deposited in active material;
2. `digitized_readout`: simulated electronics response after SiPM/ADC/noise/time processing;
3. `calibrated_energy`: reconstructed or calibrated cell energy.

These are not interchangeable targets.

The hit indicator is defined as:

$$
H_{\ell i}=
\mathbb{1}[E_{\ell i}>\tau_{\ell i}],
$$

where $\tau_{\ell i}$ is loaded from the data contract. It is never guessed from a paper. For exact raw deposition, the default is zero with a documented floating-point tolerance. For digitized data, the actual digitization threshold is mandatory.

---

## 7. Formal probabilistic model

### 7.1 Layer definitions

Treat the ECAL as layer $\ell=0$ and the HCAL as layers $\ell=1,\dots,64$.

For layer $\ell$:

- $N_\ell$: number of valid readout nodes;
- $\mathbf{e}_\ell\in\mathbb{R}_{\ge0}^{N_\ell}$: cell energies;
- $B_\ell=\sum_i e_{\ell i}$: layer visible-energy budget;
- $H_{\ell i}=\mathbb{1}[e_{\ell i}>\tau_{\ell i}]$;
- $\mathbf{r}_\ell$: positive fractions on the active-cell simplex.

For active cells:

$$
r_{\ell i}=
\frac{e_{\ell i}}
{B_\ell+\epsilon},
$$

and:

$$
\sum_{i:H_{\ell i}=1}r_{\ell i}=1
$$

when $B_\ell>0$.

The complete shower is:

$$
\mathbf{Y}=
\{B_\ell,\mathbf{H}_\ell,\mathbf{r}_\ell\}_{\ell=0}^{64}.
$$

### 7.2 Factorization

The recommended factorization is:

$$
p_\theta(\mathbf{Y}\mid\mathbf{x},\mathcal{G})
=
p_\eta(\mathbf{B}\mid\mathbf{x},\mathcal{G})
p_{\theta_0}(\mathbf{Y}_0\mid B_0,\mathbf{x},\mathcal{G}_0)
\prod_{\ell=1}^{64}
p_\theta(
\mathbf{Y}_\ell
\mid
B_\ell,
\mathbf{Y}_{\ell-K:\ell-1},
\mathbf{x},
\mathcal{G}_{\ell-K:\ell}
).
$$

The global profile generator $p_\eta$ models:

$$
\mathbf{B}=(B_0,\ldots,B_{64})
$$

jointly, preserving longitudinal correlations and the ECAL/HCAL split.

### 7.3 Global profile generator

Define:

$$
B_{\mathrm{tot}}=\sum_{\ell=0}^{64}B_\ell,
$$

$$
R_{\mathrm{vis}}=
\frac{B_{\mathrm{tot}}}{E_{\mathrm{in}}+\epsilon},
$$

and layer fractions:

$$
f_\ell=
\frac{B_\ell}{B_{\mathrm{tot}}+\epsilon}.
$$

A conditional normalizing flow models a transformed vector containing:

- $\log(B_{\mathrm{tot}}+\epsilon)$ or $\operatorname{logit}(R_{\mathrm{vis}})$ when boundedness is verified;
- an additive-log-ratio transform of $(f_0,\dots,f_{64})$;
- optionally a discrete shower-start category.

The flow is conditioned on the event embedding $\mathbf{c}_x$. It must not impose a hard upper bound on calibrated or digitized energy unless the target semantics mathematically require one. Any resampling or clipping rule must be quantified and reported.

### 7.4 Layer context

For layer $\ell$, define:

$$
\mathbf{c}_\ell=
\left[
\mathbf{c}_x,\,
\mathbf{c}_{B,\ell},\,
\mathbf{g}_\ell,\,
\operatorname{GNNPool}
(\mathbf{Y}_{\ell-K:\ell-1})
\right],
$$

where:

- $\mathbf{c}_x$: incident-condition embedding;
- $\mathbf{c}_{B,\ell}$: embedding of $B_\ell$, cumulative deposited energy, and remaining profile;
- $\mathbf{g}_\ell$: layer/material/geometry embedding;
- previous layers enter through explicit cross-layer edges and pooled summaries.

Useful cumulative features include:

$$
C_\ell=\sum_{j=0}^{\ell-1}B_j,
$$

$$
F_\ell=
\frac{C_\ell}{B_{\mathrm{tot}}+\epsilon},
$$

and the previous-layer centroid and width.

### 7.5 Conditional latent hurdle graph model

Each layer uses a conditional latent variable:

$$
\mathbf{z}_\ell
\sim
p_\psi(\mathbf{z}_\ell\mid\mathbf{c}_\ell),
$$

with a learned diagonal-Gaussian prior.

The graph decoder produces occupancy probabilities:

$$
\pi_{\ell i}
=
\sigma(a_{\ell i}),
$$

and samples:

$$
H_{\ell i}\sim
\operatorname{Bernoulli}(\pi_{\ell i}).
$$

The probability of the mask conditional on the latent is:

$$
p(\mathbf{H}_\ell\mid\mathbf{z}_\ell,\mathbf{c}_\ell)
=
\prod_i
\pi_{\ell i}^{H_{\ell i}}
(1-\pi_{\ell i})^{1-H_{\ell i}}.
$$

A shared latent and graph message passing induce correlated probabilities even though the conditional Bernoulli factorization is simple.

### 7.6 Conditional positive energies

For the active set:

$$
A_\ell=\{i:H_{\ell i}=1\},
$$

the decoder emits parameters for a $K_D$-component mixture of Dirichlet distributions:

$$
p(\mathbf{r}_{\ell,A_\ell}
\mid
\mathbf{H}_\ell,\mathbf{z}_\ell,\mathbf{c}_\ell)
=
\sum_{k=1}^{K_D}
\omega_{\ell k}
\operatorname{Dirichlet}
(
\mathbf{r}_{\ell,A_\ell};
\boldsymbol{\alpha}_{\ell k,A_\ell}
).
$$

Parameters satisfy:

$$
\omega_{\ell k}\ge0,\qquad
\sum_k\omega_{\ell k}=1,
$$

$$
\alpha_{\ell k i}
=
\operatorname{softplus}(u_{\ell k i})
+\alpha_{\min}.
$$

The generated cell energy is:

$$
\widehat{e}_{\ell i}
=
B_\ell H_{\ell i}\widehat{r}_{\ell i}.
$$

This guarantees:

- exact zeros for inactive cells;
- nonnegative positive energies;
- exact per-layer energy sum;
- a tractable conditional likelihood for energy fractions;
- event-to-event variation.

If validation shows the Dirichlet family is too restrictive, the planned upgrade is a logistic-normal or conditional spline-flow distribution on the active simplex. The initial implementation must not start with the most complex option.

### 7.7 Empty layers

If $B_\ell\le\tau_{\mathrm{layer}}$, force:

$$
\mathbf{H}_\ell=\mathbf{0},
\qquad
\mathbf{e}_\ell=\mathbf{0}.
$$

If $B_\ell>\tau_{\mathrm{layer}}$ but an occupancy sample produces no active cell, resample the mask once. If it remains empty, activate the maximum-probability valid cell and record a diagnostic counter. The fallback rate must be below $10^{-5}$ on the final test sample or the model fails.

---

## 8. Graph architecture

### 8.1 Static node features

Each node has verified static features:

- subsystem flag: ECAL or HCAL;
- layer index and normalized depth;
- $x,y,z$ centroid;
- cell area;
- cell-shape second moments;
- ganged-tile count;
- boundary indicators;
- distance to detector edges;
- valid/padding mask;
- optional absorber/scintillator material metadata when verified.

Dynamic features from prior layers include:

- hit indicator;
- `log1p` cell energy;
- fraction of layer energy;
- local neighborhood energy sums;
- local centroid-relative coordinates.

### 8.2 Static edge types

Use three relation types:

1. `INTRA`: geometric adjacency within a layer;
2. `CROSS_NEAR`: nearest or overlapping cells in preceding layers;
3. `ECAL_HCAL`: mapping from ECAL cells to the first HCAL layer.

Each edge stores:

- $\Delta x,\Delta y,\Delta z$;
- Euclidean distance;
- layer separation;
- normalized overlap area if polygon information exists;
- shared-boundary length for same-layer adjacency;
- relation type;
- source and destination cell areas.

The graph must be derived from geometry, not from event energy.

### 8.3 Message-passing block

The reference HCAL decoder uses four residual message-passing blocks. For node $i$ at block $r$:

$$
\mathbf{m}_{ji}^{(r)}
=
\phi_m^{(r)}
\left(
\mathbf{h}_j^{(r)},
\mathbf{h}_i^{(r)},
\mathbf{e}_{ji},
\mathbf{c}_\ell,
\mathbf{z}_\ell
\right),
$$

$$
\mathbf{m}_i^{(r)}
=
\sum_{j\in\mathcal{N}(i)}
\mathbf{m}_{ji}^{(r)},
$$

$$
\mathbf{h}_i^{(r+1)}
=
\operatorname{LayerNorm}
\left[
\mathbf{h}_i^{(r)}
+
\phi_u^{(r)}
(
\mathbf{h}_i^{(r)},
\mathbf{m}_i^{(r)},
\mathbf{c}_\ell,
\mathbf{z}_\ell
)
\right].
$$

Reference widths:

- event embedding: 128;
- node hidden width: 128;
- edge hidden width: 64;
- message blocks: 4;
- layer latent dimension: 16;
- Dirichlet mixture components: $K_D=3$;
- dropout: 0.0 initially, because stochasticity belongs in the generative model rather than inference-time dropout.

These values are starting specifications, not physics claims. Hyperparameter changes require an ablation record.

### 8.4 Weight sharing

- ECAL uses a separate decoder because its topology, material, and granularity differ.
- HCAL layers use one shared decoder with learned layer/depth embeddings.
- Weight sharing is essential for parameter efficiency and permits the same transition model to learn from all 64 layers.
- The model is not allowed to learn an arbitrary channel-ID embedding that bypasses geometry. A small layer embedding is allowed; a unique free embedding per readout channel is not used in the primary model.

### 8.5 ECAL module

The ECAL module uses the same hurdle formulation but may use a 2D residual CNN or a graph decoder.

Primary implementation:

- 20×20 grid;
- four residual 3×3 convolution blocks;
- hidden width 64;
- event condition and ECAL budget injected by feature-wise affine modulation;
- occupancy and mixture-Dirichlet heads;
- output passed to the HCAL through geometry-derived cross edges and pooled summaries.

A graph-only ECAL ablation is included. The primary model keeps the simpler CNN because the ECAL grid is regular.

### 8.6 Recurrent state

After generating layer $\ell$, compute:

$$
\mathbf{s}_\ell=
\operatorname{GRU}
(
\operatorname{Pool}(\mathbf{h}_\ell,\mathbf{e}_\ell),
\mathbf{s}_{\ell-1}
).
$$

The recurrent state provides a compact history beyond the explicit last five layer graphs. It contains no truth information unavailable at inference.

---

## 9. Training objective

### 9.1 Profile loss

For a normalizing flow:

$$
\mathcal{L}_{\mathrm{profile}}
=
-\log p_\eta(\mathbf{B}\mid\mathbf{x}).
$$

### 9.2 Conditional VAE loss

A posterior encoder observes the true current layer during training:

$$
q_\varphi(
\mathbf{z}_\ell
\mid
\mathbf{Y}_\ell,\mathbf{c}_\ell
)
=
\mathcal{N}
(
\boldsymbol{\mu}^{q}_\ell,
\operatorname{diag}[(\boldsymbol{\sigma}^{q}_\ell)^2]
).
$$

The learned prior is:

$$
p_\psi(
\mathbf{z}_\ell
\mid
\mathbf{c}_\ell
)
=
\mathcal{N}
(
\boldsymbol{\mu}^{p}_\ell,
\operatorname{diag}[(\boldsymbol{\sigma}^{p}_\ell)^2]
).
$$

The occupancy loss is weighted binary cross entropy:

$$
\mathcal{L}_{\mathrm{hit},\ell}
=
-\sum_i w_{\ell i}
[
H_{\ell i}\log\pi_{\ell i}
+
(1-H_{\ell i})\log(1-\pi_{\ell i})
].
$$

The positive-energy loss is mixture negative log likelihood:

$$
\mathcal{L}_{\mathrm{frac},\ell}
=
-\log
\sum_{k=1}^{K_D}
\omega_{\ell k}
\operatorname{Dir}
(
\mathbf{r}_{\ell,A_\ell};
\boldsymbol{\alpha}_{\ell k,A_\ell}
).
$$

The latent regularizer is:

$$
\mathcal{L}_{\mathrm{KL},\ell}
=
D_{\mathrm{KL}}
\left[
q_\varphi(\mathbf{z}_\ell\mid\mathbf{Y}_\ell,\mathbf{c}_\ell)
\Vert
p_\psi(\mathbf{z}_\ell\mid\mathbf{c}_\ell)
\right].
$$

The layer loss is:

$$
\mathcal{L}_\ell
=
\lambda_h\mathcal{L}_{\mathrm{hit},\ell}
+
\lambda_f\mathcal{L}_{\mathrm{frac},\ell}
+
\beta_{\mathrm{KL}}(t)\mathcal{L}_{\mathrm{KL},\ell}.
$$

Use KL warmup to prevent posterior collapse. Initial values:

- $\lambda_h=1$;
- $\lambda_f=1$ after normalization by active-cell count;
- $\beta_{\mathrm{KL}}$ linearly increases from 0 to 1 over the first 20% of training.

### 9.3 Observable regularization

Small auxiliary losses may be used for physically important differentiable observables:

- transverse centroid;
- transverse RMS;
- hit multiplicity;
- local energy concentration;
- cumulative longitudinal profile.

For observable $O_j$:

$$
\mathcal{L}_{\mathrm{obs}}
=
\sum_j
\lambda_j
\operatorname{Huber}
(
O_j(\widehat{\mathbf{Y}}),
O_j(\mathbf{Y})
).
$$

These are secondary. They cannot replace distributional validation and must not dominate the probabilistic loss.

### 9.4 Full objective

$$
\mathcal{L}
=
\mathcal{L}_{\mathrm{profile}}
+
\sum_{\ell=0}^{64}
\mathcal{L}_\ell
+
\mathcal{L}_{\mathrm{obs}}.
$$

Loss terms are logged separately. A run is invalid if only the summed loss is saved.

---

## 10. Teacher forcing and rollout stability

Training only on true previous layers creates exposure bias: at inference, the model conditions on its own imperfect samples.

Use a curriculum:

1. epochs 1–10: 100% teacher forcing;
2. epochs 11–30: linearly reduce true-context probability to 0.7;
3. remaining epochs: sample the context source per event and layer with true-context probability 0.5;
4. final fine-tuning: complete 65-layer generated rollouts for a small subset of each batch.

Generated context is detached between layers in the first implementation to control memory. End-to-end differentiable rollouts are an optional later experiment.

Every validation cycle must include:

- teacher-forced validation loss;
- free-running full-shower validation metrics.

A model with good teacher-forced loss but poor rollout closure fails.

---

## 11. Data pipeline

### 11.1 Immutable raw zone

Raw files in Cloud Storage are read-only. Record:

- URI;
- object generation/version;
- byte size;
- SHA-256 or CRC32C;
- Geant4 version;
- physics list;
- detector geometry version;
- digitization configuration;
- event generator configuration.

### 11.2 Canonical event store

Recommended canonical format: consolidated Zarr, event-major chunking.

Arrays:

- `event_id`: `[N]`;
- `p4_GeV`: `[N,4]`;
- `vertex_cm`: `[N,3]` or fixed metadata;
- `ecal_energy_GeV`: `[N,400]`;
- `hcal_energy_GeV`: `[N,64,100]`;
- `hcal_valid_mask`: `[64,100]`;
- optional `event_weight`: `[N]`;
- split label or immutable split hash.

Recommended chunks:

- event chunk: 512–2048, tuned by benchmark;
- HCAL stored as float32 in canonical data;
- training may cast to float16/bfloat16 after loading;
- geometry stored separately as Parquet/NPZ and loaded once per worker.

The canonical conversion must be restartable and idempotent.

### 11.3 Split policy

Use a stable hash of `event_id`, not row order.

Primary split:

- train: 80% = approximately 612,000 events;
- validation: 10% = approximately 76,500;
- locked test: 10% = approximately 76,500.

The exact counts depend on valid events after contract filtering and must be reported.

Stratify diagnostics across:

- energy;
- $\theta$;
- $\phi$;
- entrance radius;
- shower-start layer;
- total visible response.

Do not stratify using generated outputs when assigning the locked test split unless the rule is frozen before model development.

### 11.4 Interpolation stress tests

Create narrow energy windows inside 50–250 GeV that are excluded from the main training data and used only for interpolation tests. Suggested centers are 80, 140, and 220 GeV with widths chosen to retain at least 5,000 events per window. If the source uses discrete beam energies, use leave-one-energy-out tests instead.

### 11.5 Data-quality gates

Before training:

1. all required arrays exist;
2. all energies are finite;
3. cell energies are nonnegative within documented numerical tolerance;
4. four-momentum units and mass shell pass;
5. target-energy definition is identified as total or kinetic energy;
6. every ECAL event has 400 channels;
7. every HCAL event maps to 6,390 valid channels;
8. layer counts are exactly 100 for 1–63 and 90 for 64;
9. `cellID=-100` is absent;
10. no duplicate `(layerID,cellID)` exists after mapping;
11. geometry hashes match the run metadata;
12. ganged-channel counts and areas are valid;
13. train/validation/test event IDs are disjoint;
14. no preprocessing statistic uses validation or test data;
15. a 1,000-event round trip raw→canonical→ntuple reproduces the target exactly within float tolerance.

No training job may start if a gate fails.

---

## 12. Baselines and ablations

The proposed model is accepted only if it beats credible alternatives.

### 12.1 Required baselines

**B0: Conditional histogram/parametric baseline**

- sample total and layer energies from binned conditional distributions;
- simple centroid/spread parameterization;
- establishes minimum credible speed.

**B1: Independent hurdle MLP**

- same global profile;
- no graph edges and no previous-layer context;
- tests whether geometry and recurrence add value.

**B2: Layerwise CNN/grid baseline**

- map HCAL channels onto a deterministic padded lattice representation;
- tests whether the GNN is required.

**B3: Conditional autoencoder or VAE over the full padded tensor**

- one-shot generation;
- tests sequential latency versus global coherence.

**B4: Strong literature-inspired baseline**

Choose one based on implementation cost:

- conditional flow matching/diffusion on graph nodes;
- an iCaloFlow/L2L-style layerwise flow;
- a geometry-aware transformer.

### 12.2 Mandatory ablations

- raw four-momentum only versus raw plus derived features;
- previous-layer context $K=1,3,5$;
- no recurrent state versus recurrent state;
- no global profile generator;
- single Dirichlet versus three-component mixture;
- centroid-only ganged geometry versus full union-shape features;
- ECAL CNN versus ECAL graph;
- teacher forcing only versus scheduled sampling;
- channel-ID embedding prohibited primary model versus a controlled diagnostic model.

The final architecture must be selected by locked validation metrics and measured latency, not by preference.

---

## 13. Evaluation protocol

### 13.1 Low-level distributions

Evaluate conditionally in energy and angle bins:

- total ECAL energy;
- total HCAL energy;
- total visible ZDC energy;
- ECAL/HCAL fraction;
- per-layer energy;
- cumulative longitudinal energy;
- shower-start layer;
- hit multiplicity per layer;
- cell occupancy;
- positive cell-energy spectrum;
- maximum-cell energy;
- top-$k$ energy fractions;
- transverse centroid;
- transverse RMS and higher moments;
- radial energy profile around the incident trajectory;
- local-neighbor energy correlations;
- cross-layer energy correlations;
- event-to-event covariance matrix of layer energies;
- leakage proxies from late-layer energy.

### 13.2 Statistical metrics

Report:

- histogram ratios with bootstrap confidence intervals;
- Wasserstein-1 distance;
- Jensen–Shannon divergence where bins are well populated;
- Kolmogorov–Smirnov statistic for selected one-dimensional observables;
- covariance/correlation residuals;
- Fréchet Physics Distance and Kernel Physics Distance where the feature implementation is validated;
- classifier two-sample test AUC.

A classifier AUC of 0.5 means indistinguishable under that classifier. A single classifier is never sufficient; use at least:

- a high-level-observable classifier;
- a hit-level GNN or sparse-network classifier.

### 13.3 Downstream physics closure

Freeze one reconstruction pipeline and apply it identically to Geant4 and FastMC samples.

Required comparisons:

- reconstructed energy scale;
- reconstructed energy resolution;
- angular/position resolution;
- any neutron identification or classification score used by the group;
- correlations of reconstructed quantities with incident energy and angle.

Also perform train-on-Geant4/test-on-FastMC and train-on-FastMC/test-on-Geant4 comparisons for the reconstruction model. Large asymmetry indicates missing shower features.

### 13.4 Same-condition stochastic closure

Select at least 100 fixed four-momenta. For each, generate at least 1,000 FastMC replicas and compare to Geant4 ensembles at matching or tightly binned conditions.

Check:

- mean response;
- variance;
- tails;
- layer covariance;
- shower-start distribution;
- spatial spread;
- rare low-response and late-shower cases.

### 13.5 Acceptance thresholds

These are project engineering gates, not universal standards.

For the locked 50–250 GeV target test set:

- mean total visible-energy bias: ≤1% in every sufficiently populated energy bin;
- reconstructed energy-scale difference: ≤1%;
- reconstructed energy-resolution difference: ≤5% relative;
- reconstructed angular-resolution difference: ≤5% relative;
- mean ECAL/HCAL fraction difference: ≤2% relative;
- mean layer-energy profile difference: ≤3% for layers carrying at least 1% of shower energy;
- mean hit-multiplicity difference: ≤5% per populated layer;
- occupancy absolute error: ≤0.01 for channels with reference occupancy ≥0.05;
- high-level classifier AUC: ≤0.58, aspiration ≤0.55;
- hit-level classifier AUC: ≤0.62, aspiration ≤0.58;
- no physics-constraint violations;
- mask fallback rate: < $10^{-5}$;
- no statistically significant energy-dependent bias hidden by inclusive averaging.

Thresholds may be tightened with the supervisor before the locked test is opened. They may not be relaxed after seeing locked-test results without declaring a new development cycle and a new test set.

### 13.6 Speed benchmark

Measure:

- Geant4 wall-clock time per event on specified CPU hardware;
- FastMC batch-1 CPU;
- FastMC batch-1 GPU;
- FastMC throughput at batches 32, 128, 512, and 1024;
- preprocessing and serialization separately;
- model-only inference separately;
- peak memory;
- startup overhead.

Minimum project speed gate:

- at least 20× faster than Geant4 for latency-oriented batch-1 inference on available production hardware;
- at least 100× greater throughput in batched mode;
- aspiration: 1,000× or more batched throughput.

No speedup number is claimed before this benchmark.

---

## 14. Vertex AI execution design

### 14.1 Principles

- custom container with all dependencies pinned;
- code and configuration committed before each run;
- input and output URIs are immutable run metadata;
- first tests use the smallest credible compute;
- local NVMe staging for canonical shards when it improves throughput;
- checkpoints and metrics written to Cloud Storage;
- preemption-safe periodic checkpoints;
- mixed precision only after numerical equivalence tests.

### 14.2 Job sequence

**Job 0: CPU data audit**

- sample 10,000 events;
- validate schema, units, geometry, and conversion;
- output `data_audit.json`.

**Job 1: single-GPU overfit smoke test**

- 1,024 events;
- overfit one small subset;
- verify all loss terms decrease;
- generate complete showers;
- check no NaN/Inf and exact tensor contracts.

**Job 2: baseline sweep**

- train B0–B3 with a fixed small budget;
- benchmark fidelity and speed.

**Job 3: proposed model pilot**

- 10% training data;
- one GPU;
- validate rollout stability and graph throughput.

**Job 4: full training**

- full training split;
- checkpoint by validation composite score;
- no test access.

**Job 5: ablations**

- only ablations that passed the minimum-credible pilot;
- keep a complete trial ledger.

**Job 6: locked evaluation**

- run once after model and thresholds are frozen;
- store generated showers, metrics, plots, and hashes.

### 14.3 Suggested environment variables

- `GCP_PROJECT_ID`;
- `GCP_REGION`;
- `GCS_RAW_URI`;
- `GCS_CANONICAL_URI`;
- `GCS_RUNS_URI`;
- `VERTEX_SERVICE_ACCOUNT`;
- `ARTIFACT_REGISTRY_IMAGE`;
- `GEOMETRY_URI`.

No bucket or project name is hard-coded in source.

---

## 15. Repository architecture

```text
zdc-fastmc/
├── README.md
├── plan.md
├── one_shot_prompt.md
├── pyproject.toml
├── Makefile
├── Dockerfile
├── cloudbuild.yaml
├── configs/
│   ├── data.yaml
│   ├── geometry.yaml
│   ├── model.yaml
│   ├── train.yaml
│   ├── eval.yaml
│   └── vertex.yaml
├── data/
│   └── geometry/
│       └── README.txt
├── src/
│   └── zdc_fastmc/
│       ├── __init__.py
│       ├── contracts.py
│       ├── physics.py
│       ├── geometry.py
│       ├── data.py
│       ├── transforms.py
│       ├── profile_flow.py
│       ├── ecal_generator.py
│       ├── hcal_generator.py
│       ├── model.py
│       ├── losses.py
│       ├── train.py
│       ├── sample.py
│       ├── evaluate.py
│       └── vertex_job.py
├── scripts/
│   ├── validate_repo.py
│   └── stage_data.py
├── vertex/
│   └── submit_custom_job.py
├── tests/
│   ├── test_physics.py
│   ├── test_contracts.py
│   └── test_geometry_contract.py
└── .github/
    └── workflows/
        └── ci.yml
```

The supplied repository is a rigorous scaffold, not a falsely completed simulator. The coding agent is responsible for implementing model modules under the gates in `one_shot_prompt.md`.

---

## 16. Implementation phases and stop/go gates

### Phase 0 — Evidence freeze

Deliver:

- Geant4 version and physics list;
- geometry version;
- exact energy semantics;
- threshold/time/noise convention;
- vertex convention;
- raw schema;
- channel map and ganging map.

**Gate:** all six are known and versioned.

### Phase 1 — Canonicalization

Deliver:

- deterministic converter;
- canonical Zarr;
- geometry graph;
- split manifest;
- round-trip test.

**Gate:** all data QA tests pass.

### Phase 2 — Physics observables

Deliver a trusted observable library and Geant4 reference report.

**Gate:** observables reproduce independent ROOT/Python spot checks.

### Phase 3 — Baselines

Train B0–B3.

**Gate:** at least one baseline generates valid showers and establishes a measured fidelity/speed reference.

### Phase 4 — Global profile

Train and validate the 65-dimensional conditional profile flow.

**Gate:** total and per-layer energy distributions pass profile thresholds before spatial modeling begins.

### Phase 5 — ECAL generator

Train ECAL hurdle generator.

**Gate:** ECAL occupancy, energy, centroid, and spatial width close on validation data.

### Phase 6 — HCAL teacher-forced generator

Train shared layer generator with true previous layers.

**Gate:** per-layer conditional validation closes.

### Phase 7 — Free-running rollout

Enable scheduled sampling and full-shower generation.

**Gate:** errors do not grow catastrophically with depth; late-layer distributions and leakage proxies close.

### Phase 8 — Full evaluation and ablations

Select final model using validation only.

**Gate:** architecture and thresholds frozen.

### Phase 9 — Locked test

Run once.

**Gate:** all acceptance criteria pass. If not, label the model not production-ready, diagnose, create a new test split before further tuning, and repeat.

### Phase 10 — Packaging

Deliver:

- inference container;
- model checkpoint;
- preprocessing artifact;
- geometry artifact;
- model card;
- validation report;
- speed report;
- deterministic example;
- API/ntuple adapter.

---

## 17. Main risks and mitigations

### Risk 1: “Detected/deposited energy” is ambiguous

**Impact:** model trains on the wrong physical target.

**Mitigation:** hard enum in the data contract; block training until identified.

### Risk 2: four-momentum does not determine entrance point

**Impact:** spatial shower distribution appears irreducibly multimodal or biased.

**Mitigation:** include vertex or confirm a fixed vertex and detector transform.

### Risk 3: ganged readout hides physical-tile energies

**Impact:** true-tile generation is unidentifiable.

**Mitigation:** train in readout space; only enable true-tile mode with pre-ganging labels.

### Risk 4: independent hit sampling breaks shower clusters

**Impact:** wrong multiplicity and spatial correlations.

**Mitigation:** conditional latent variables, graph message passing, recurrent state, mixture distribution, and hit-level classifier tests. Upgrade to graph flow matching if needed.

### Risk 5: teacher-forcing exposure bias

**Impact:** late-layer errors accumulate.

**Mitigation:** scheduled sampling and mandatory full-rollout validation.

### Risk 6: layerwise generation is too slow

**Impact:** fidelity is good but speed target fails.

**Mitigation:** shared lightweight graph block, batched events, static compiled graph, `torch.compile`/export benchmarking, smaller $K$, and optional parallel block generation. Compare against one-shot baseline.

### Risk 7: profile normalization creates low-energy artifacts

**Impact:** artificial hits or distorted threshold behavior.

**Mitigation:** occupancy mask generated before simplex energy assignment; exact zeros retained; threshold closure explicitly tested.

### Risk 8: 0–300 GeV dataset distribution is imbalanced

**Impact:** poor 50–250 GeV conditional fidelity.

**Mitigation:** inspect energy density; use balanced sampling or loss weighting; report effective sample size by bin.

### Risk 9: good histogram agreement but missing correlations

**Impact:** downstream analysis bias.

**Mitigation:** classifier tests, covariance closure, repeated-condition tests, and reconstruction transfer closure.

### Risk 10: model learns channel IDs rather than geometry

**Impact:** brittle memorization and poor interpretability.

**Mitigation:** no free per-channel embeddings in the primary model; geometry features and weight sharing.

---

## 18. Why this proposal is defensible

The central factorization is already supported by successful calorimeter fast-simulation directions:

- layerwise/autoregressive generation has been used to preserve longitudinal consistency;
- inductive layer transition models reduce parameter count;
- graph methods are suitable for irregular geometries;
- modern calorimeter benchmarks require both fidelity and speed;
- the cited ZDC study demonstrates that graph representations are effective for this detector class.

The proposed contribution is not merely “a backward CNN.” It is a detector-specific conditional generative model that combines:

- exact mixed ECAL/HCAL geometry;
- a global longitudinal energy model;
- a recurrent graph transition over irregular and ganged HCAL channels;
- a hurdle distribution for exact sparsity;
- a conditional simplex distribution for positive cell energies;
- explicit four-momentum and impact conditioning;
- strict Geant4 and downstream-reconstruction closure.

The proposal is therefore suitable to present to a high-energy-physics supervisor as a serious implementation and validation program.

---

## 19. References

1. S. Agostinelli et al., “Geant4—a simulation toolkit,” *Nuclear Instruments and Methods in Physics Research A* 506 (2003) 250–303. DOI: 10.1016/S0168-9002(03)01368-8.
2. J. Allison et al., “Recent developments in Geant4,” *Nuclear Instruments and Methods in Physics Research A* 835 (2016) 186–225. DOI: 10.1016/j.nima.2016.06.125.
3. Geant4 Collaboration, “FTFP_BERT Physics List Guide,” official Geant4 documentation.
4. R. Milton et al., “Design and simulation of a SiPM-on-tile ZDC for the future EIC, and its performance with graph neural networks,” *Nuclear Instruments and Methods in Physics Research A* 1079 (2025) 170613. DOI: 10.1016/j.nima.2025.170613; arXiv:2406.12877.
5. C. Krause et al., “CaloChallenge 2022: a community challenge for fast calorimeter simulation,” *Reports on Progress in Physics* 88 (2025) 116201. DOI: 10.1088/1361-6633/ae1304; arXiv:2410.21611.
6. C. Krause and D. Shih, “CaloFlow: Fast and Accurate Generation of Calorimeter Showers with Normalizing Flows,” *Physical Review D* 107 (2023) 113003. arXiv:2106.05285.
7. M. R. Buckley et al., “Inductive Simulation of Calorimeter Showers with Normalizing Flows,” *Physical Review D* 109 (2024) 033006. arXiv:2305.11934.
8. T. Buss et al., “Convolutional L2LFlows: Generating Accurate Showers in Highly Granular Calorimeters Using Convolutional Normalizing Flows,” *Journal of Instrumentation* 19 (2024) P09003. arXiv:2405.20407.
9. D. Kobylianskii et al., “CaloGraph: Graph-based diffusion model for fast shower generation in calorimeters with irregular geometry,” arXiv:2402.11575.
10. V. Mikuni and B. Nachman, “Score-based Generative Models for Calorimeter Shower Simulation,” *Physical Review D* 106 (2022) 092009. arXiv:2206.11898.
11. V. Mikuni and B. Nachman, “CaloScore v2: Single-shot Calorimeter Shower Simulation with Diffusion Models,” arXiv:2308.03847.
12. S. Schnake et al., “CaloPointFlow II: Generating Calorimeter Showers as Point Clouds,” arXiv:2403.15782.
13. F. Ernst et al., “Normalizing Flows for High-Dimensional Detector Simulations,” *SciPost Physics* 18 (2025) 081. arXiv:2312.09290.
14. D. Smith et al., “Fast multi-geometry calorimeter simulation with conditional self-attention variational autoencoders,” arXiv:2411.05996.
15. T. Buss et al., “AllShowers: One model for all calorimeter showers,” arXiv:2601.11716.
16. S. Lai et al. (CALICE), “Software Compensation for Highly Granular Calorimeters using Machine Learning,” *Journal of Instrumentation* 19 (2024) P04037. arXiv:2403.04632.
17. Google Cloud, “Create custom training jobs” and “Cloud Storage FUSE,” official Vertex AI and Cloud Storage documentation.

---

## 19. Operational definition of the loss function and scientific accuracy

### 19.1 The loss function is not “distance to the most similar shower”

For a fixed incident four-momentum, Geant4 can produce many physically valid showers. Therefore, minimizing

$$
\min_j \|\widehat{\mathbf Y}-\mathbf Y_j\|
$$

against the nearest reference event is not acceptable as the principal objective. It encourages memorization, has unstable nearest-neighbor assignments, does not define a normalized conditional density, and can reward a generator for covering only a subset of shower modes.

The model instead minimizes a proper probabilistic score. In the reference implementation this is a decomposed negative log-likelihood plus a small auxiliary physics term:

$$
\mathcal L_{\mathrm{train}}
=
\lambda_P\mathcal L_{\mathrm{profile}}
+\lambda_H\mathcal L_{\mathrm{hit}}
+\lambda_E\mathcal L_{\mathrm{positive\ energy}}
+\beta(t)\mathcal L_{\mathrm{KL}}
+\lambda_O\mathcal L_{\mathrm{observable}}.
$$

Every term is normalized before weighting and is logged separately.

### 19.2 Global-profile loss

Let

$$
E_{\mathrm{vis}}=\sum_i Y_i,
\qquad
f_j=\frac{B_j}{E_{\mathrm{vis}}},
\qquad
\sum_{j=0}^{64}f_j=1,
$$

where $B_0$ is the ECAL energy budget and $B_1,\ldots,B_{64}$ are HCAL layer budgets. A conditional density model predicts

$$
p_\eta(E_{\mathrm{vis}},\mathbf f\mid\mathbf x).
$$

Its loss is

$$
\mathcal L_{\mathrm{profile}}
=-\frac{1}{N}\sum_{n=1}^{N}
\log p_\eta(E_{\mathrm{vis}}^{(n)},\mathbf f^{(n)}\mid\mathbf x^{(n)}).
$$

The executable baseline uses a conditional logistic-normal density. The production upgrade is a conditional spline flow, provided it improves locked validation metrics enough to justify its complexity.

### 19.3 Occupancy or hurdle loss

Define the thresholded hit label

$$
h_{ni}=\mathbb 1[Y_{ni}>T_i],
$$

where $T_i$ is frozen from the detector readout convention or fitted using training data only. The model predicts a hit logit $a_{ni}$ and probability

$$
\pi_{ni}=\sigma(a_{ni}).
$$

The weighted binary cross-entropy is

$$
\mathcal L_{\mathrm{hit}}
=-\frac{1}{\sum_{ni}m_{ni}w_{ni}}
\sum_{n,i}m_{ni}w_{ni}
\left[
 h_{ni}\log\pi_{ni}
 +(1-h_{ni})\log(1-\pi_{ni})
\right],
$$

where $m_{ni}$ excludes invalid padding and $w_{ni}$ compensates for severe zero/nonzero imbalance. Weights are capped to prevent a few rare channels from dominating training.

### 19.4 Positive-energy loss

The energy term is evaluated only where the reference channel is active. The executable baseline uses a log-normal density:

$$
\log Y_{ni}\mid h_{ni}=1
\sim
\mathcal N(\mu_{ni},\sigma_{ni}^2),
$$

so

$$
\mathcal L_{\mathrm{positive\ energy}}
=
-\frac{1}{N_+}
\sum_{n,i:h_{ni}=1}
\log p_\theta(Y_{ni}\mid h_{ni}=1,\mathbf c_{ni}).
$$

The production model should compare this baseline against a mixture-Dirichlet fraction model or conditional flow. The fraction formulation is preferable when exact layer-budget conservation is required:

$$
\mathbf r_{\ell,A_\ell}
=\frac{\mathbf Y_{\ell,A_\ell}}{B_\ell},
\qquad
\mathbf r_{\ell,A_\ell}\sim
\sum_{k=1}^{K_D}\omega_{\ell k}
\operatorname{Dir}(\boldsymbol\alpha_{\ell k}).
$$

### 19.5 Latent KL loss

For a conditional latent model,

$$
q_\varphi(\mathbf z_\ell\mid\mathbf Y_\ell,\mathbf c_\ell)
\quad\text{and}\quad
p_\psi(\mathbf z_\ell\mid\mathbf c_\ell)
$$

must agree at inference. The regularizer is

$$
\mathcal L_{\mathrm{KL}}
=
\frac{1}{65}
\sum_{\ell=0}^{64}
D_{\mathrm{KL}}(q_\varphi\Vert p_\psi).
$$

Use a linear warmup

$$
\beta(t)=\min\left(1,\frac{t}{0.2T}\right)
$$

over the first 20% of optimization steps. A nonzero reconstruction loss with a near-zero KL throughout training is treated as possible posterior collapse and must be investigated.

### 19.6 Auxiliary observable loss

Only differentiable, event-level observables may be used, with small weights:

$$
\mathcal L_{\mathrm{observable}}
=\sum_k \gamma_k
\operatorname{Huber}
\left(
\widetilde O_k(\widehat{\mathbf Y}),
\widetilde O_k(\mathbf Y)
\right),
$$

where $\widetilde O_k$ is standardized using training-set statistics. Candidate observables are total visible energy, ECAL fraction, longitudinal centroid, transverse RMS, hit multiplicity, and late-layer leakage. This term must remain secondary; otherwise the model can match means while destroying fluctuations.

Initial weights are

$$
\lambda_P=1,
\quad\lambda_H=1,
\quad\lambda_E=1,
\quad\lambda_O=0.05.
$$

They are starting values, not immutable constants. Any change requires an ablation and a trial-ledger entry.

### 19.7 What “accuracy” means for a stochastic simulator

There is no meaningful scalar percentage of exactly correct cells. Accuracy is established through conditional distributional closure against a locked Geant4 test set.

For an observable $O$ in condition bin $b$, define the relative mean bias

$$
\delta_{\mu,O,b}
=
\frac{
\mathbb E_{\mathrm{FastMC}}[O\mid b]
-
\mathbb E_{\mathrm{G4}}[O\mid b]
}{
\max(|\mathbb E_{\mathrm{G4}}[O\mid b]|,\epsilon)
}.
$$

For energy resolution $R=\sigma(E_{\mathrm{rec}})/\mu(E_{\mathrm{rec}})$, define

$$
\delta_{R,b}
=
\frac{R_{\mathrm{FastMC},b}-R_{\mathrm{G4},b}}
{R_{\mathrm{G4},b}}.
$$

For occupancy,

$$
\Delta_{\mathrm{occ},i,b}
=
P_{\mathrm{FastMC}}(Y_i>T_i\mid b)
-
P_{\mathrm{G4}}(Y_i>T_i\mid b).
$$

These are accompanied by:

- Wasserstein-1 distance for physically interpretable scale differences;
- Kolmogorov-Smirnov statistics for selected one-dimensional marginals;
- Jensen-Shannon divergence for sufficiently populated histograms;
- covariance and correlation residuals;
- high-level and hit-level classifier two-sample AUC;
- downstream reconstruction scale and resolution closure;
- measured generation latency and throughput.

### 19.8 Bootstrap uncertainty

Every reported bias and resolution difference receives a 95% nonparametric bootstrap confidence interval. Events are resampled independently within each frozen condition bin. Use at least 1,000 bootstrap replicates in final evaluation. A gate fails when the point estimate exceeds the threshold; the interval is reported to distinguish clear failures from borderline statistical fluctuations. The locked decision rule itself must be frozen before test-set access.

### 19.9 Conditional bins

At minimum, evaluate in incident-energy bins

$$
[50,75),[75,100),[100,150),[150,200),[200,250]\ \mathrm{GeV},
$$

then subdivide by angle or entrance radius where there are enough events. Inclusive agreement cannot compensate for a conditional failure. Bins with fewer than 100 events are marked low-statistics and are not silently merged after seeing model performance.

### 19.10 Classifier two-sample test

Construct a balanced sample of Geant4 and FastMC showers and train a classifier under cross-validation. Its AUC is

$$
\operatorname{AUC}=P[s(\mathbf Y_{\mathrm{FastMC}})>s(\mathbf Y_{\mathrm{G4}})].
$$

After orienting the score so AUC is at least 0.5:

- 0.5 means the chosen classifier cannot distinguish the samples;
- a larger value exposes discrepancies;
- it does not prove physical equivalence when near 0.5.

Use two independent feature spaces: engineered high-level observables and a sparse hit-level network. The final gate is high-level AUC $\le0.58$ and hit-level AUC $\le0.62$.

### 19.11 Frozen acceptance table

The reference implementation loads the following from `configs/eval.yaml`:

| Quantity | Required locked-test closure |
|---|---:|
| Mean total visible-energy bias | $\le1\%$ in every populated energy bin |
| Reconstructed energy-scale bias | $\le1\%$ |
| Relative energy-resolution difference | $\le5\%$ |
| Relative angular-resolution difference | $\le5\%$ |
| Mean ECAL/HCAL fraction difference | $\le2\%$ |
| Mean populated-layer profile difference | $\le3\%$ |
| Mean hit-multiplicity difference | $\le5\%$ |
| Channel occupancy absolute error | $\le0.01$ where reference occupancy is at least 0.05 |
| High-level classifier AUC | $\le0.58$ |
| Hit-level classifier AUC | $\le0.62$ |
| Invalid/negative/padded energy | zero violations |
| Batch-1 speedup | $\ge20\times$ |
| Batched throughput speedup | $\ge100\times$ |

A model is called **usable** only if all mandatory gates pass simultaneously. The report must not average failed bins into a passing global score.

### 19.12 Development score versus final decision

During model development, a validation-only ranking score may be used:

$$
S_{\mathrm{dev}}
=
\sum_m w_m
\min\left(
\frac{|d_m|}{\tau_m},
5
\right),
$$

where $d_m$ is a validation discrepancy and $\tau_m$ its acceptance threshold. Lower is better. This score ranks models on the validation set only. It never replaces the component table and is never the locked-test acceptance criterion.

### 19.13 Executable implementation

The repository now contains:

- `src/zdc_fastmc/losses.py`: weighted hurdle BCE, positive-energy NLL, Gaussian KL, auxiliary observable loss, finite-value guards, and separately named outputs;
- `src/zdc_fastmc/evaluate.py`: one-dimensional metrics, bootstrap intervals, conditional energy reports, energy resolution, cross-validated classifier AUC, and frozen gate evaluation;
- `src/zdc_fastmc/train.py`: KL warmup, gradient clipping, and a reference subsystem training step;
- `configs/train.yaml`: initial loss weights and teacher-forcing schedule;
- `configs/eval.yaml`: frozen evaluation bins and acceptance thresholds;
- unit tests that check finite gradients, stochastic generation, exact tensor/mask contracts, and evaluation behavior.

The included code is a complete runnable reference implementation and smoke-test baseline. Scientific production still requires the exact detector geometry, event schema, Geant4 metadata, and Vertex data URIs that are intentionally not invented in this repository.


## 20. Final implementation audit and corrected status

The v0.2 implementation closes three material defects found during the second QA pass:

1. **Complete detector training:** the training objective now includes ECAL and all 64 HCAL layers; the earlier reference step optimized only ECAL.
2. **Identifiable longitudinal coordinates:** the profile model now uses an additive-log-ratio transform for the 65-component simplex rather than treating 65 logged fractions as independent unconstrained variables.
3. **Physical upstream conditioning:** every HCAL layer now receives the actual previous-layer energy map during teacher-forced training and the generated previous-layer map during free-running sampling.

The implementation also separates the two meanings of completion. The software path is executable and tested. Scientific completion still requires the exact production geometry, source ntuple schema, frozen Geant4 configuration, and held-out validation.

### 20.1 Compute recommendation

Proceed only through a minimum-credible reduced-model gate. Begin with 50k–100k events, mandatory baselines, and free-running validation. Full Vertex AI scaling is authorized only if the structured model improves multivariate closure over simpler baselines and retains a plausible path to the speed requirement. See `COMPUTE_DECISION.md`.

### 20.2 Presentation materials

- `PITCH_COLLEGE_STUDENTS_5MIN.md`: science-fair explanation for a general college audience.
- `PITCH_SUPERVISOR_5MIN.md`: physics-centered compute-allocation pitch.
