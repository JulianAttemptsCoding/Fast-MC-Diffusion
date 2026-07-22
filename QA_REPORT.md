# QA report

Updated 2026-07-16 after wiring the pipeline to the real dataset and running the first
real (non-synthetic) overfit smoke tests. This pass found three real bugs the earlier
synthetic-only smoke tests could not have caught, because synthetic random data never
produces the pathological inputs (exact zeros, near-collapsed scale) that real showers
routinely do.

## Executed checks

- Editable package installation: PASS
- Unit tests: 18/18 PASS (up from 8; added mixture-Dirichlet, KL/prior-posterior, and
  numerical-stability regression tests)
- Repository structural validator: PASS
- Ruff static lint gate: PASS
- Static type checking (mypy): PASS, 0 issues across 17+ source files
- Full 764,940-event Gate B data audit: PASS, run as a real Vertex CustomJob directly
  against GCS (not a local/synthetic run) -- see `artifacts/audit/preflight.json` and
  the job's own `data_audit_full.json`/`.md` output
- Geometry-derivation Vertex job: PASS, geometry hash reproduced exactly between local
  and cloud runs
- Overfit smoke test on real canonical data (not synthetic): initially FAILED twice
  (see below), now PASS after three fixes

## Defects found and fixed (this pass)

1. **ALR reference-component fragility.** `fractions_to_alr` used the *last* of the
   65 longitudinal components (HCAL layer 64, the deep leakage tail) as the reference
   denominator. Real showers routinely deposit exactly zero energy there, and with
   the previous `eps=1e-8` clamp the resulting log-ratio could reach ~18 in magnitude
   -- enough that a random-init Normal likelihood produced a finite-but-enormous NLL
   whose *gradient* overflowed to NaN during backward. Fixed by (a) using the ECAL
   component (index 0, essentially never exactly zero) as the reference instead, and
   (b) raising `eps` to `1e-3`, bounding the worst-case log-ratio to ~6.9. The
   synthetic smoke test never has exact zeros, so this never surfaced until real data
   was used.
2. **Profile-flow scale floor too permissive.** `ConditionalProfile`'s predicted
   `scale` could collapse to ~1e-4 at random initialization; combined with a
   mismatched `mu`, `(y-mu)/scale` reached the thousands, again producing a
   finite-but-enormous loss with an overflowing gradient. Raised the floor from
   `1e-4` to `0.1` (`ConditionalProfile.MIN_SCALE`).
3. **`lgamma(0) = +inf` in the mixture-Dirichlet log-likelihood, discarded-branch
   gradient leak.** Any batch row with zero active cells (extremely common: most
   individual HCAL layers are empty for most events) makes `alpha_sum == 0` for that
   row, and `lgamma(0) = +inf`. `torch.where` correctly discards that row's *forward*
   contribution, but PyTorch still computes a backward pass through the discarded
   branch -- the `+inf` (and its NaN gradient) leaked into every upstream shared
   parameter (the condition encoder, both generators' input layers) regardless of
   which rows were actually active. Fixed by guarding `alpha_sum` away from zero
   *before* it reaches `lgamma`, not just discarding the output after. This is the
   most severe of the three: the first two produced large-but-recoverable losses,
   this one produced an outright `+inf` that corrupted every training step, on every
   batch that happened to include even one all-empty-layer row -- i.e. essentially
   every real batch.

All three were caught specifically because a real overfit run (256- and then 32- and
finally 4-event batches of actual canonical data) was attempted for the first time
this pass, rather than continuing to rely on the dense random synthetic smoke data
used previously. The fixes are covered by new regression tests
(`test_alr_stable_when_last_component_is_exactly_zero`,
`test_log_prob_gradient_finite_when_some_rows_have_no_active_cells`) so they cannot
silently regress.

## Defects found and fixed (continued: memory/scale and remaining KL instability)

4. **Dense O(N^2) edge tensor in HCAL message passing.** The edge-conditioned message
   block materialized a `[B,N,N,2*width+edge_width]` tensor per layer, retained across
   all 64 unrolled layers for one backward pass. At batch 32, width 32 this reached
   tens of GB and segfaulted (a genuine out-of-memory crash, reproducible
   single-threaded, so not the earlier documented thread-oversubscription issue).
   The detector geometry is genuinely sparse (interior hex nodes have exactly 6
   neighbors); rewrote to a fixed-width neighbor list
   (`geometry.neighbor_list_from_adjacency`) gathered per node instead of a dense
   adjacency matrix, precomputed once per model instance and reused across every
   forward call. Cuts the edge tensor by roughly 16x and removes the scaling problem
   entirely -- verified stable through 30 training steps at batch 64 afterward
   (previously crashed by batch 32).
5. **VAE prior/posterior sigma floor, same class of bug as defect 2.** The
   `ecal_generator.py`/`hcal_generator.py` latent prior and posterior networks used
   the same `softplus(raw) + 1e-4` floor as the original profile-flow bug. KL between
   an untrained random prior and posterior reached ~965 million at step 1 of a real
   training run (gradient clipping and the new finite-gradient guard kept this from
   crashing, and the loss did monotonically recover over ~15 steps as the network
   self-corrected, but this is not a floor a production run should rely on).
   Raised to `MIN_LATENT_SIGMA = 0.1`, matching `ConditionalProfile.MIN_SCALE`.

After all five fixes, a 30-step overfit run on 64 real events (batch 64, hcal_width
32) shows clean monotonic convergence with no NaN/Inf and no crash: total loss
24.1M -> 89.1 (steps 1 -> 18, the first fix attempt without the sigma-floor fix
recovered on its own via gradient clipping, demonstrating defense-in-depth; the
sigma-floor fix then closes the root cause).

## Prior defects (earlier passes, still fixed, unaffected by this pass)

- Full ECAL + 64-layer HCAL training path (previously ECAL-only).
- ALR simplex coordinates for the 65-component profile (previously independent
  logged fractions).
- Explicit previous-layer energy conditioning for HCAL.
- Triangular-lattice synthetic test geometry (test-only) vs. the now-real,
  data-derived production geometry with ganged-channel detection.

## Environment note

CPU runs require `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` on this machine --
unrestricted thread oversubscription previously caused severe slowdown and, with the
new edge-conditioned HCAL message passing, has also been observed to segfault
(distinct from the NaN-gradient bugs above, which reproduce even single-threaded).
The edge-conditioned message passing is also considerably slower per step in eager
CPU execution than the earlier plain-adjacency version (dense O(N^2) edge features
recomputed every layer); production overfit/training runs should use GPU, per the
plan's own Job 1 design, not CPU.

## Honest implementation boundary

This repository is a complete runnable reference implementation, now verified against
the real 765k-event dataset through Gate B and a real (bug-fixed) overfit smoke test.
It is still not a trained production FastMC: no training run beyond a small local
overfit check has completed, no locked-test evaluation has run, and Geant4
version/physics list/exact ganging-pair identity remain outside what the data itself
can answer (see `artifacts/audit/preflight.json` and `preflight_addendum_1.json`).
