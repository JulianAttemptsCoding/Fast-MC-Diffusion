# Five-Minute Compute-Allocation Pitch: Physics-Conditioned Layerwise Graph FastMC for the Neutron ZDC

## Spoken pitch

The proposed study is a bounded surrogate-model experiment for 50-to-250-GeV single-neutron ZDC showers. The input is the incident neutron four-momentum, plus the production vertex if it is not fixed. The target is the complete digitized or deposited-energy response of 400 ECAL channels and 6,390 valid HCAL readout channels.

The scientific hypothesis is that the conditional detector-response distribution can be factorized into a global longitudinal profile and a layerwise spatial process. That factorization follows the physical organization of a hadronic shower without claiming to reproduce individual Geant4 interaction steps.

Geant4 samples transport, interaction lengths, hadron-nucleus final states, secondary production, electromagnetic subshowers, energy loss, and sensitive-detector scoring. At 50 to 250 GeV under FTFP_BERT, the final response contains large event-to-event fluctuations: first-interaction depth, invisible energy, electromagnetic fraction, lateral spread, and leakage. A deterministic regression is therefore inadequate.

The model has three stages.

First, a conditional logistic-normal profile model samples the total visible energy and a 65-component simplex: one ECAL fraction and 64 HCAL layer fractions. This enforces a coherent longitudinal energy budget.

Second, a conditional residual CNN generates the 20-by-20 ECAL map.

Third, a weight-shared recurrent GNN generates the HCAL one layer at a time. Nodes are readout channels; edges encode the measured hexagonal-neighbor topology. Each layer receives incident kinematics, static geometry, layer index, recurrent shower state, and the previous layer’s energy. Every node has a hurdle distribution: a Bernoulli occupancy head and a conditional log-normal positive-energy head. Sampled positive energies are normalized to the sampled layer budget.

The model is trained by maximum likelihood, not by matching each event to its nearest Geant4 shower. The loss contains the negative log-likelihood of the total and longitudinal profile, class-balanced occupancy likelihood, and positive-energy likelihood on active cells. The current implementation trains both ECAL and all 64 HCAL layers with teacher forcing. Free-running rollout is used for validation, because teacher-forced accuracy can hide accumulated layerwise errors.

The main reason to spend compute is that the hypothesis is testable with a staged kill-gate plan. We do not need to commit immediately to a large hyperparameter search.

Stage zero is data and geometry validation. We must freeze the Geant4 version, physics list, production vertex, threshold and digitization semantics, exact channel-centroid table, ganging map, and event identifiers. If those are unavailable, the study stops.

Stage one uses approximately 50,000 to 100,000 events to train three minimum baselines: a conditional mean template, an independent hurdle MLP, and the proposed layerwise model at reduced width. This determines whether longitudinal conditioning and graph structure produce measurable gains.

Stage two scales the best candidate to the full training partition. The test set remains locked. We compare conditional bins in energy and angle, with special interpolation holds such as training around but not at selected energies.

The acceptance criteria are distributional. In every sufficiently populated physics bin, the target is at most one-percent bias in mean response, five-percent relative disagreement in resolution, controlled closure of longitudinal profiles, ECAL-to-HCAL fraction, hit multiplicity, occupancy maps, centroids, widths, start depth, and leakage. We add classifier two-sample tests and bootstrap confidence intervals. No single score is allowed to override a visible physics failure.

The speed claim is also gated. We require at least 20-times Geant4 speed at batch one and 100-times in throughput mode, measured end to end on documented hardware. A thousand-times gain is an aspiration, not a promised result.

The principal risks are clear. First, 765,000 events may still undersample rare tails. Second, the readout ganging makes physical-tile generation unidentifiable, so the target must remain the recorded channel format unless tile-level truth exists. Third, four-momentum alone does not specify impact position unless the source vertex is fixed. Fourth, layerwise autoregression may be slower than a one-shot generator. Fifth, excellent average histograms can coexist with incorrect correlations.

My recommendation is to approve a minimum-credible Vertex AI study, not a full production campaign. The initial budget should cover canonicalization, baselines, and one reduced layerwise model. Continue only if the graph model improves held-out multivariate closure over simpler baselines and shows a plausible route to the speed gate. This makes the proposal scientifically useful even if the final answer is negative, because it will establish whether this detector requires a structured autoregressive model or whether a simpler surrogate is sufficient.

## Decision requested

Approve compute through the reduced-model gate. Do not approve large-scale tuning until the geometry/data contract passes and the reduced model beats the mandatory baselines on free-running held-out closure.
