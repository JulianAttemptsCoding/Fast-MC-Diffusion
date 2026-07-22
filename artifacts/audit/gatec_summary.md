# Gate C: baseline comparison

Updated 2026-07-17 with the real full-scale run (supersedes the earlier local
dev-shard estimate below). Run: Vertex CustomJob `8725140995701735424`
(`zdc-fastmc-hurdlegraph-gatec-baselines-20260717`), n1-highmem-8, real GCS canonical
data (10 shards staged, 182,508-event training pool / 24,048-event validation pool
available; used 20,000 train / 2,000 val / 300 eval events; B1 trained 1,500 steps).
Full output: `gs://asiop-zdc-1-zdc-reco-us-central1/runs/zdc-fastmc-hurdlegraph/20260717-gatec/gatec_baselines.json`.

Both baselines generate valid full showers and produce a measured fidelity/speed
reference, satisfying Gate C's minimum requirement.

| metric | B0 (conditional histogram) | B1 (independent hurdle MLP) |
|---|---:|---:|
| total-energy relative mean bias | 3.83 | 7.70 |
| total-energy Wasserstein-1 | 16.99 | 32.59 |
| total-energy KS | 0.213 | 0.140 |
| total-energy JS | 0.073 | 0.019 |
| high-level classifier AUC | 0.903 | 0.988 |
| latency (s/event, batch-1, CPU) | 0.0069 | 0.0580 |
| B1 teacher-forced train loss (first -> last) | -- | 7204.3 -> -57.0 |

## Real finding: B1 does NOT beat B0 at this scale -- and that's the point of the gate

At full scale, B1 is worse than B0 on every metric except KS and JS (which disagree
with Wasserstein-1/bias here, likely reflecting that KS/JS are less sensitive to the
tail-heavy mean-bias effect than Wasserstein-1). This is the opposite ranking from an
earlier, much smaller local smoke test (3,500 train events, 400 B1 steps), where B1
looked clearly better. Both results are real; the ranking flipped with scale/budget,
which is exactly why Gate C mandates measuring this rather than assuming a more
"sophisticated" model automatically wins.

The likely cause is directly visible in B1's own training curve: teacher-forced loss
converged cleanly (7204 -> -57 over 1,500 steps), but the *free-running* evaluation
(actual `.sample()` calls, not teacher-forced replay) is where the bias is measured --
and B1's per-step training subsamples only 8 of 64 HCAL layers per gradient step (a
speed shortcut in `train_b1`), so at 1,500 steps each individual layer receives only
~190 effective updates on average. This is a textbook instance of the exposure-bias
gap the plan explicitly warns about (`one_shot_prompt.md`: "Run free-running
validation; teacher-forced metrics are never sufficient" / "A model with good
teacher-forced loss but poor rollout closure fails") -- caught here in practice, not
just as a theoretical risk. B1's classifier AUC (0.988, worse than B0's 0.903) is
consistent with the same explanation: undertrained per-layer heads produce a
detectably wrong spatial/occupancy pattern even where the aggregate bias were
otherwise acceptable.

This does not indicate a bug in B1's architecture -- it indicates its current training
budget (1,500 steps, 8/64-layer subsampling) is insufficient at this scale, which is
useful, actionable signal before spending real compute on the (much more expensive)
primary hurdle-graph model with the same profile-flow + per-layer-head structure. The
primary model's own free-running validation (running now as part of the CPU pilot
training job) is the direct test of whether the same gap appears there.

## Superseded: earlier local dev-shard estimate (2026-07-16)

Local dev shard (3,500 train / 500 held-out, 100-event eval, B1 400 steps): B0 bias
10.50, B1 bias 0.38 (B1 appeared to beat B0 by ~27x). That comparison used far less
data and training budget in both directions and does not hold at real scale -- kept
here only to document that the ranking is budget/scale-sensitive, not to be treated as
current.

## Not yet done

- Increase B1's training budget (steps, full 64-layer-per-step coverage instead of
  8-layer subsampling) and re-measure before drawing a final Gate C conclusion.
- B2 (layerwise CNN/grid baseline), B3 (conditional VAE), B4 (strong literature
  baseline) are not yet implemented.
