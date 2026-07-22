# Compute Decision Memo

## Recommendation

**GO for a minimum-credible experiment; NO-GO for unrestricted full-scale tuning.**

## Initial authorized scope

1. Freeze data semantics, geometry, Geant4 version, physics list, vertex convention, and event split.
2. Run dataset QA and build conditional observables.
3. Train three low-cost baselines plus one reduced PC-LHGG model on 50k–100k events.
4. Evaluate free-running samples on held-out energy/angle bins.
5. Scale only if the structured model beats simpler baselines and is compatible with the speed target.

## Stop conditions

Stop before full training if any of the following occurs:

- Exact readout geometry or target-energy semantics cannot be recovered.
- Event identity cannot be made leakage-safe.
- Four-momentum does not determine impact position and vertex information is unavailable.
- Reduced model fails to improve longitudinal and multivariate closure over the independent hurdle baseline.
- Measured autoregressive inference makes the minimum speed target implausible.
- Rare-tail statistics are too sparse to support the intended downstream analysis.
