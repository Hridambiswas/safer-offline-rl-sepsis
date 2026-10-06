# Pre-registered analysis plan — certified deferral (goals G1 and G4)

*Fixed on 2026-10-05 (IST) and committed to the repository **before** step s12 was run on the full
cohort and before the certified policy was evaluated on any test set.*

## 1. Method (Theorem 1, [docs/theory/G1_certified_deferral_theorem.md](../theory/G1_certified_deferral_theorem.md))
- Base model: the trained Q-ensemble "+ A + B + C" (`ours_ABC`), seeds 0–4 — unchanged.
- Candidates: behaviour-anchored deferral policies over
  τ ∈ {0.3, 1, 2, 3, 5, 10, 30} × n_min ∈ {0, q₁₀, q₂₅ of training n̂} × κ ∈ {0, 0.5, 1, 2} ×
  δ_D ∈ {0.5, 0.7, 0.8, 0.9} (336 candidates).
- Validation split (3,037 stays) divided at random (seed 2026) into half A (selection) and half B
  (certification).
- Selection on half A: maximise the 95 % betting lower bound over candidates × truncation
  c ∈ {1.5, 2, 3, 5, 10, 20, 50}.
- Certification on half B: one 95 % (δ = 0.05) betting lower bound (Waudby-Smith & Ramdas 2024) on the
  improvement in value over the clinicians' policy; deploy the candidate if the bound is ≥ 0,
  otherwise deploy the clinicians' policy. Done separately for each of the 5 training seeds.
- Implementation: `pipeline/s12_certify.py`, `src/rlsepsis/eval/certify.py`; method name `ours_cert`.

## 2. Primary endpoints
- **P1 — certificate (validation half B).** For each seed: certified or not, and the certified bound
  (upper bound on the mortality change, percentage points).
- **P2 — held-out evaluation, MIMIC-IV test.** Δ mortality of `ours_cert` vs the clinicians' policy,
  WDR under the same estimator, seed-combined 95 % CI (decision 0011).
  *Non-inferior* if the upper CI bound is < +1.0 pp; *superior* if the upper bound is < 0.
- **P3 — external validation, eICU (quality-filtered hospitals).** Same criteria; eICU all hospitals as
  sensitivity.

## 3. Secondary (descriptive)
FQE Δ; safety (OOD, extreme dose, dead-end rate); deferral rates; the certified frontier over τ
(half-B bounds per τ); subgroups with seed-combined CIs.

## 4. Interpretation rules
- If no seed is certified, the method deploys the clinicians' policy; P2–P3 are then Δ = 0 by
  construction and the result is reported as "the data do not certify an improvement at 95 %
  confidence".
- Only P1–P3 are confirmatory. Every other number is descriptive.

## 5. Transparency
The MIMIC-IV test and eICU splits were evaluated descriptively in runs 1–3 (including the τ frontier).
The choices above — candidate grid, δ, split seed, bound, truncation grid, non-inferiority margin — were
fixed without using any test-set number beyond those already reported. The certificate itself uses
validation data only. Theorem 1 relies on the clinician model being the behaviour policy (A2) and on no
unmeasured confounding (A1); both are reported as limitations.

## Amendment 1 (registered 2026-10-05, after attempt 1, before attempt 2)

**What happened in attempt 1.** The pre-registered procedure certified all 5 seeds with bounds that are
impossible (guaranteed mortality reductions of 46–75 percentage points against a 27 % baseline). The
diagnosis (decision 0012): the clinician model's probability floor makes the per-decision importance
ratio average about 1.02 instead of 1 for policies that avoid rare doses, i.e. assumption A2 is violated;
the candidates changed almost every decision (0.3 % deferred), so the error compounded over ~11 steps
(trajectory weights inflated by ~24 %, up to 2.4 × at τ = 0.3), and selection over 336 candidates picked
exactly the candidates that exploit it. Attempt 1's outputs are kept and reported; they are not a result.

**Changes for attempt 2 (fixed before running it):**
1. *Robust certificate (Theorem 2).* Trajectory weights are deflated by (1 + η0)^(−K), K = number of
   changed decisions, with η0 = 0.05 (5 % per-decision error of the clinician model, twice the measured
   average inflation). The robustness value η* of the deployed certificate is reported.
2. *A2 falsification guard.* A candidate is not deployed if the 95 % lower bound of E[min(ŵ, c)] on half B
   exceeds 1.
3. *Real deferral.* Eligibility thresholds are set from TRAINING data so that D changes few decisions:
   n_min ∈ {50, 75, 90 % quantiles of training n̂} and an advantage margin ∈ {75, 90, 95, 99 % quantiles of
   the pessimistic advantage on training states}; τ, κ and δ_D grids unchanged (1,344 candidates).
4. Everything else (split seed 2026, δ = 0.05, betting bound, truncation grid, endpoints P1–P3,
   non-inferiority margin +1.0 pp) is unchanged.

## Amendment 2 — cross-fitted certification (registered 2026-10-05, before running it)

**Why.** Attempt 2 (η0 = 0.05, Amendment-1 deferral thresholds, 1,518 certification stays) certified
nothing. The simulator (method validation, docs/theory/G3_simulator_validation.md) showed why: with
η = 0.05 or with the Amendment-1 thresholds the certificate has no power at any data size, whereas with η
matched to the actual per-decision error of the clinician model (≈ 1–2 %) it certifies true gains and
never certified a truly worse policy, and the A2 guard blocks η = 0. On MIMIC-IV validation the measured
per-decision inflation was 1.020–1.026. Amendment 2 therefore increases the certification data and sets η
to the measured error. It uses development data only; the test sets are evaluated once, at the end.

**Design (pipeline/s14_crossfit.py).**
1. MIMIC-IV development stays (train + validation, 24,295 stays, one per patient) split at random
   (seed 2027) into folds 1 and 2.
2. For fold k, everything is built from the other fold only (90 / 10 internal split for early stopping,
   temperature scaling and checkpoint selection): GRU encoder, clinician model, coverage, dead-end network,
   and the Q-ensemble "+ A + B + C" for seeds 0–4.
3. Candidates on fold k: τ ∈ {1, 2, 3, 5, 10, 30} × n_min ∈ {0, q50, q90 of the other fold's n̂} ×
   margin ∈ {0, q75, q95 of the other fold's pessimistic advantage} × κ ∈ {0, 1} × δ_D ∈ {0.5, 0.8}
   (216 candidates).
4. Fold k split at random (seed 2028) into half A (selection) and half B (certification, ≈ 6,000 stays).
   Selection and certification exactly as Theorem 2 with δ = 0.05, betting bound, truncation grid
   {1.5, 2, 3, 5, 10, 20, 50}, A2 guard.
5. **Primary robustness η = 0.02**; sensitivity η ∈ {0.01, 0.05}; the robustness value η* is reported.
6. Deployed policy per (fold, seed): the certified candidate at η = 0.02, otherwise the clinicians' policy.

**Endpoints.**
- **C1** — number of the 10 (fold, seed) pairs certified at η = 0.02, and their certified bounds.
- **C2** — MIMIC-IV test: Δ mortality of the deployed policies vs the clinicians' policy (WDR, same
  estimator, CI combining patient resampling and the spread across the 10 (fold, seed) pairs).
  Non-inferior if the upper bound < +1.0 pp; superior if the upper bound < 0.
- **C3** — eICU quality-filtered hospitals, same criteria; all hospitals as sensitivity.

**Interpretation.** C1–C3 are the confirmatory endpoints of Amendment 2; P1–P3 of attempt 2 stand as
reported. If no pair is certified, the deployed policy is the clinicians' and C2–C3 are Δ = 0 by
construction. Expected power is modest: in the simulator, η = 0.02 certified a policy in 1 of 10 datasets
at 5,000 and at 20,000 certification stays (η = 0.01: 8 of 10; η = 0.05: 0 of 10), and no setting ever
deployed a truly worse policy (0 of 23 certificates). At η = 0.01 the certified bound overstated the true
gain in 1 of 10 datasets at ≥ 5,000 stays, so η = 0.01 is reported as sensitivity only.

**Fixed before running:** fold seed 2027, half seed 2028, the 216-candidate grid, η = 0.02, δ = 0.05,
truncation grid, non-inferiority margin +1.0 pp. pipeline/s14_crossfit.py and this amendment are committed
to the repository before s14 is executed (see the git history).

## Amendment 3 — guard applied during selection (registered 2026-10-05, post hoc, before running it)

**Status: secondary, post hoc.** Registered after the fold-1 results of Amendment 2 were seen and before
any Amendment 3 computation. Amendment 2 remains the confirmatory analysis and is reported in full,
whatever Amendment 3 shows.

**What happened in Amendment 2 (fold 1, seeds 0–4).** Selection on half A chose, for every seed, a
candidate without deferral (τ = 1, n_min = 0, margin = 0, ≈ 11.4 changed decisions per stay) whose
half-A lower bound was the largest because its weights exploit the clinician model's error. On half B the
A2 guard fired at every η (lower bounds of E[min(ŵ (1+η)^−K, c)] of 1.6–1.8 at η = 0.02), so nothing was
certified and the clinicians' policy was deployed — the guard worked, but selection never considered a
candidate the guard would accept.

**Change.** Theorems 1–2 hold for any selection rule on half A. Selection now excludes every (candidate,
truncation c) whose half-A guard exceeds 1 and maximises the half-A lower bound among the rest; if none is
eligible, the clinicians' policy is deployed. Everything else is identical to Amendment 2: folds and fold
models (reused from s14, not retrained), the 216 candidates, halves (seed 2028), δ = 0.05, η = 0.02
primary (0.01, 0.05 sensitivity), betting bound, truncation grid, the one-time evaluation of the deployed
policy on MIMIC-IV test and eICU, and the non-inferiority margin. Code: `pipeline/s15_crossfit_guarded.py`.

**Endpoints.** G1: number of the 10 (fold, seed) pairs certified at η = 0.02, their bounds and robustness
values; G2 / G3: the deployed policies on MIMIC-IV test / eICU, as C2 / C3. Interpretation: any
certificate is valid by Theorem 2 (given A1, A2(η), A3); because this amendment was registered after
seeing Amendment 2's selection behaviour, it is reported as a secondary analysis.

## Final protocol (Amendment 4) — confirmatory (registered 2026-10-06, before running it)

**Status.** The confirmatory analysis of the paper. It supersedes Amendments 2–3 as the primary analysis;
attempts 1–2 and Amendments 2–3 remain reported in full. Registered after the guard inversion (s16),
the clinician-model study (s17) and the synthetic test of the final rule (tests/test_final_rule.py) —
none of which used outcomes of the certification data beyond those already reported for Amendments 2–3.

**What changed and why.**
1. *Clinician model (s17, choice pre-specified by validation NLL).* V5: an ensemble of 5 MLPs (256 units,
   3 layers) on [GRU state z, previous fluid and vasopressor bins, current features clipped to ±10,
   measurement mask], early stopping and temperature scaling on the internal split, probability floor
   1e-6. The old model saw only z: it gave repeating the previous dose 38.4 % on average while clinicians
   repeat at 56.6 % of decisions (validation NLL 1.556 → 1.287; inverted guard for a non-deferring
   reference policy 0.0625 → ≤ 0.0025). For eICU (evaluation only) the 5-fold cross-fitted clinician
   model uses the same inputs and the V4 architecture (single network) to bound compute.
2. *Final certification rule* (`select_and_certify_final`, certify.py). The A2 guard is computed at the
   largest truncation c = 50 both in selection (half A: only candidates whose guard passes at η are
   considered; the half-A lower bound is maximised over candidate × truncation) and in certification
   (half B). Deploy iff the half-B bound ≥ 0 and the half-B guard passes. Robustness value η* and the
   inverted guard η_L are reported for every certificate.
3. *Fresh patient folds.* Fold seed 2031 and half seed 2032 (Amendments 2–3: 2027 / 2028). The patients
   are the same 24,295 development stays; this is disclosed.

**Unchanged.** Two folds, every model fitted on the other fold (90 / 10 internal split); the 216-candidate
grid; δ = 0.05; **η = 0.02 primary** (0.01 and 0.05 sensitivity); betting bound; truncation grid
{1.5, 2, 3, 5, 10, 20, 50}; "+ A + B + C" ensembles for seeds 0–4; one-time evaluation of the deployed
policy on MIMIC-IV test, eICU (57 hospitals) and eICU (all hospitals, sensitivity); non-inferiority
margin +1.0 pp. Code: `pipeline/s18_final_certification.py`.

**Endpoints.**
- **F1** — number of the 10 (fold, seed) pairs certified at η = 0.02, with bounds, η* and η_L. Each
  certificate is a valid statement at δ = 0.05 (Theorem 2 under A1, A2_loc(η), A3); across 10 pairs the
  expected number of false certificates is ≤ 0.5 (union bound; the 5 seeds of a fold share data).
- **F2 / F3** — deployed policies vs the clinicians on MIMIC-IV test / eICU: WDR (primary) and FQE,
  combined over the 10 pairs; non-inferior if the upper bound < +1.0 pp, superior if < 0.

**Interpretation, fixed in advance.** "Certified improvement" is claimed only if at least one pair is
certified at η = 0.02 *and* F2–F3 do not contradict it (non-inferior on MIMIC-IV test and eICU). The
number of certifying pairs is reported with the union-bound caveat; sensitivity results (η = 0.01, 0.05)
are descriptive. If nothing is certified, the result is reported as such.
