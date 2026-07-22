# Research basis for loss and validation design

## Primary references

1. CaloChallenge 2022, arXiv:2410.21611. It evaluates calorimeter generators with complementary one-dimensional physics observables, FPD/KPD, classifier AUC, generation time, and model size. This supports a metric battery rather than a single accuracy percentage.
2. L2LFlows / Convolutional L2LFlows, arXiv:2302.11594 and arXiv:2405.20407. These models generate calorimeter showers causally through depth and condition a layer on incident energy, its layer-energy allocation, and up to five preceding layers. This supports the global-profile plus layerwise conditional factorization.
3. iCaloFlow, arXiv:2305.11934. It uses an inductive sequence of normalizing flows between consecutive layers and distillation for speed, supporting shared layerwise generation as a defensible baseline.
4. Kansal et al., arXiv:2211.10295. This studies generative-model evaluation in HEP as two-sample goodness-of-fit testing and motivates classifier and feature-space tests.
5. Geant4 Physics List Guide and application-developer documentation. These establish that FTFP_BERT combines high- and lower-energy hadronic models and that calorimeter response arises from transported primaries and secondaries with sensitive-volume energy scoring. The surrogate therefore learns the marginal detector response, not microscopic trajectories.

## Decisions supported by the review

- Do not use eventwise nearest-neighbor distance as the primary loss.
- Train a conditional probability model with separate zero occupancy and positive-energy terms.
- Model total visible energy and longitudinal layer allocation explicitly.
- Validate conditional distributions, correlations, downstream reconstruction, and speed.
- Use classifier AUC only as one diagnostic; AUC near 0.5 does not prove equivalence.
- Keep exact geometry and readout ganging in the data contract.
