# Final Research Review

## Conclusions incorporated

1. **Broad evaluation is mandatory.** CaloChallenge compares models using one-dimensional physics observables, classifier AUCs, KPD/FPD-style distribution metrics, generation time, and model size. The repository therefore rejects any single “accuracy” number as sufficient.
2. **Layerwise conditioning is defensible.** Convolutional L2LFlows and related layer-to-layer flow models support decomposing calorimeter generation by depth while conditioning on incident energy and prior layers.
3. **Geometry-aware generation is appropriate.** CaloDiffusion and point-cloud/graph approaches show that detector geometry should be encoded rather than flattened without structure.
4. **FTFP_BERT is a valid reference configuration for collider calorimetry.** Geant4 documentation describes elastic, inelastic, and capture components and recommends FTFP_BERT for collider applications and calorimeter response/shower-shape agreement. The exact Geant4 release and physics-list configuration must nevertheless be frozen with the dataset.
5. **Fast simulation is a conditional surrogate, not a microscopic replacement.** It learns the detector-response distribution represented by the training simulation and requires revalidation after detector, material, physics-list, threshold, or digitization changes.

## Primary sources

- CaloChallenge 2022, arXiv:2410.21611.
- Convolutional L2LFlows, arXiv:2405.20407.
- CaloDiffusion, arXiv:2308.03876.
- Classifier and FPD/KPD evaluation discussion, arXiv:2211.10295.
- Geant4 FTFP_BERT Physics List Guide, Geant4 11.4 documentation.
- Geant4 application-developer physics-process documentation.
- ParaFlow, arXiv:2503.21461, for detector-configuration conditioning and tail limitations.

## Research-driven design changes

- Added a longitudinal simplex model before cell generation.
- Kept occupancy and positive energy as separate stochastic heads.
- Added previous-layer energy conditioning and free-running validation.
- Added mandatory baselines and staged compute gates.
- Added conditional binning, bootstrap uncertainty, classifier tests, and explicit tail checks.
- Restricted the supported target to readout-channel space when physical tiles are ganged.
