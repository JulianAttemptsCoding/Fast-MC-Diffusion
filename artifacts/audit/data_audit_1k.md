# Data audit -- 1k (1000 events)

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
  "median_relative_residual": 5.8405078107170993e-08,
  "p99_relative_residual": 1.7654083706020174e-07,
  "max_relative_residual": 2.3598133225277707e-07
}
```

## reconstructed_neutron_mass_gev
```json
{
  "median": 0.939581036567688,
  "mean": 0.9395842552185059,
  "std": 0.0015801695408299565,
  "reference_gev": 0.9395654205
}
```

## energy_range_gev
```json
{
  "min": 1.0336887836456299,
  "max": 299.98284912109375,
  "median": 154.37783813476562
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
  "hcal_sentinel_hits": 28086,
  "hcal_sentinel_energy_leakage_fraction_of_total": 0.007087739184498787
}
```

## duplicate_channel_hits_within_event
```json
{
  "n_ecal_duplicate_cell_instances": 0,
  "n_hcal_duplicate_cell_instances": 284126,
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
  "mean": 3.9346954822540283,
  "median": 2.929314136505127,
  "std": 4.428759574890137
}
```

## ecal_hcal_split
```json
{
  "mean_ecal_gev": 1.6687241792678833,
  "mean_hcal_gev": 2.2659716606140137
}
```

## hit_multiplicity
```json
{
  "ecal_mean": 103.172,
  "ecal_max": 325,
  "hcal_mean": 1444.633,
  "hcal_max": 3423
}
```

## split_disjointness
```json
{
  "pass": true,
  "counts": {
    "train": 789,
    "validation": 108,
    "test": 103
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
