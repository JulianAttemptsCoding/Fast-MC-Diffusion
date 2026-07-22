# Data audit -- 10k (10000 events)

Source: `C:\Users\Julia\OneDrive\Desktop\coding\ASIoP\ML ZDC all 1\myTree_20251117_765k_0to300GeV_neutron_All.root`

## finite_values
```json
{
  "pass": true,
  "n_nonfinite_events": 0
}
```

## nonnegative_energies
```json
{
  "pass": true,
  "n_negative_cells": 0
}
```

## unique_event_ids
```json
{
  "pass": true,
  "n_duplicate_ids": 0
}
```

## mass_shell_residual
```json
{
  "median_relative_residual": 5.7463090286091756e-08,
  "p99_relative_residual": 1.727923404359899e-07,
  "max_relative_residual": 2.366092672900777e-07
}
```

## reconstructed_neutron_mass_gev
```json
{
  "median": 0.939581036567688,
  "mean": 0.9395613074302673,
  "std": 0.0015322521794587374,
  "reference_gev": 0.9395654205
}
```

## energy_range_gev
```json
{
  "min": 0.9396394491195679,
  "max": 299.994384765625,
  "median": 151.91314697265625
}
```

## exact_cell_counts
```json
{
  "ecal_cells": 400,
  "hcal_valid_cells": 6390,
  "hcal_layer64_valid": 90,
  "pass": true
}
```

## sentinel_removal
```json
{
  "ecal_sentinel_hits": 0,
  "hcal_sentinel_hits": 278779,
  "hcal_sentinel_energy_leakage_fraction_of_total": 0.007606334052979946
}
```

## duplicate_channel_hits_within_event
```json
{
  "n_ecal_duplicate_cell_instances": 0,
  "n_hcal_duplicate_cell_instances": 2770952,
  "interpretation": "expected multi-hit accumulation per channel per event, summed correctly -- not an error"
}
```

## layer64_padding_exact_zero
```json
{
  "pass": true,
  "n_nonzero_padding_cells": 0
}
```

## total_visible_energy_gev
```json
{
  "mean": 4.170657157897949,
  "median": 2.8910205364227295,
  "std": 4.946643829345703
}
```

## ecal_hcal_split
```json
{
  "mean_ecal_gev": 1.949995756149292,
  "mean_hcal_gev": 2.2206614017486572
}
```

## hit_multiplicity
```json
{
  "ecal_mean": 109.4266,
  "ecal_max": 345,
  "hcal_mean": 1412.5618,
  "hcal_max": 3563
}
```

## split_disjointness
```json
{
  "pass": true,
  "counts": {
    "train": 7998,
    "validation": 979,
    "test": 1023
  },
  "note": "hash partition is disjoint by construction (single deterministic bucket per event_id)"
}
```

## vertex_fixed
```json
{
  "pass": true,
  "vertex_cm": [
    -91.74075549722879,
    -3.0,
    3548.890682778745
  ]
}
```
