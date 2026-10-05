# G4 — Results of the pre-registered certified-deferral analysis

Plan: [analysis_plan_G4.md](analysis_plan_G4.md) (committed before attempt 1; Amendment 1 committed
before attempt 2). Theory: [Theorems 1–2](../theory/G1_certified_deferral_theorem.md).
Date: 2026-10-05.

## Attempt 1 (original plan) — invalid, reported as a negative result
All 5 seeds were "certified" with impossible bounds (guaranteed mortality reductions of 46–75 pp against
a 27 % baseline). Cause (decision 0012): the clinician model's probability floor made the per-decision
importance ratio average ≈ 1.02 instead of 1 (assumption A2 violated); D deferred only 0.3 % of decisions,
so the error compounded over ~11 steps; selection over 336 candidates picked the candidates that exploit
it. This motivated Theorem 2 and Amendment 1.

## Attempt 2 (Amendment 1) — the confirmatory result

**P1 — certificate (validation half B, 1,518 stays, δ = 0.05, η0 = 0.05).**

| Seed | Selected τ | n_min | margin | κ | δ_D | changed decisions / stay | certified bound: Δ mortality ≤ | A2 guard | certified |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 156 | 1.60 | 0.5 | 0.5 | 0.019 | +1.04 pp | 0.990 | no |
| 1 | 1 | 658 | 1.53 | 0.5 | 0.5 | 0.009 | +0.37 pp | 0.996 | no |
| 2 | 1 | 156 | 1.55 | 0 | 0.5 | 0.020 | +0.53 pp | 0.994 | no |
| 3 | 1 | 156 | 1.50 | 0.5 | 0.5 | 0.021 | +0.84 pp | 0.992 | no |
| 4 | 3 | 658 | 2.09 | 2 | 0.5 | 0.006 | +0.49 pp | 0.995 | no |

No seed is certified, so the method deploys the clinicians' policy (Theorem 1: never an uncertified
change). The guard did not fire: with real deferral the clinician model is no longer exploited.

**P2 / P3 — held-out evaluation of the deployed policy** (Δ mortality vs the clinicians' policy, WDR,
same estimator, seed-combined 95 % CI; non-inferiority margin +1.0 pp):

| Split | Δ mortality, pp [95 % CI] | Non-inferior (upper < +1.0) | Superior (upper < 0) |
|---|---|---|---|
| MIMIC-IV test (P2) | +0.02 [−0.31, +0.37] | **yes** | no |
| eICU quality-filtered (P3) | +0.13 [−0.19, +0.44] | **yes** | no |
| eICU all hospitals (sensitivity) | +0.12 [−0.09, +0.33] | yes | no |

These are non-inferior by construction (the deployed policy is the clinicians'); the small offsets are
FQE re-fit noise of a numerically perturbed copy of the same policy.

**Certified frontier (descriptive; half-B bound of the best-on-A candidate per τ):**

| τ | 0.3 | 1 | 2 | 3 | 5 | 10 | 30 |
|---|---|---|---|---|---|---|---|
| mean bound on Δ mortality (pp) | +0.80 | +0.68 | +0.62 | +0.59 | +0.58 | +0.51 | +0.50 |
| best seed (pp) | +0.54 | +0.37 | +0.39 | +0.41 | +0.43 | +0.42 | +0.40 |

## Interpretation
1. **What is guaranteed.** With 95 % confidence and a 5 % per-decision tolerance for clinician-model
   error, every candidate the data could support is at most 0.4–1.0 pp worse than the clinicians — and the
   method deploys none of them, so the deployed policy is exactly as good as current practice.
2. **What is not.** No improvement can be certified from 1,518 certification stays. The uncertified
   method of runs 1–3 (−0.70 pp [−1.55, +0.17]) points the same way, but "probably better" is not
   "certified better".
3. **Where improvement could become certifiable** is a question of data size: the simulator experiment
   (G3) measures the certificate's power at 1,500 / 5,000 / 20,000 certification stays, and
   cross-fitting (certifying on half of the 24,000 MIMIC-IV development stays instead of 1,518) is the
   natural next step.
4. **The negative attempt is itself a contribution:** without deferral, a certificate built on an
   estimated behaviour policy can be gamed by selection; Theorem 2 and the guard prevent it.

## Amendment 2 — cross-fitted certification (confirmatory; run 2026-10-05)

Plan: [Amendment 2](analysis_plan_G4.md) (committed before the run); code: `pipeline/s14_crossfit.py`.
Two patient folds of the 24,295 MIMIC-IV development stays; for each fold, encoder, clinician model,
coverage, dead-end network and the "+ A + B + C" ensemble (seeds 0–4) fitted on the other fold (10,934
+ 1,214 stays); 216 candidates; selection on half A, one certificate on half B (≈ 6,074 stays — 4 × the
1,519 of attempt 2).

**C1 — certificates: 0 of 10 (fold, seed) pairs certified, at every η.**

| η | certified | A2 guard fired | selected candidate (all 10 pairs) | changed decisions / stay | raw bound on Δ mortality |
|---|---|---|---|---|---|
| 0.01 | 0 / 10 | 10 / 10 | τ = 1, n_min = 0, margin = 0, κ = 0, δ_D = 0.8, c = 50 | 11.38 | −53 to −60 pp (impossible) |
| 0.02 (primary) | 0 / 10 | 10 / 10 | same | 11.38 | −41 to −48 pp (impossible) |
| 0.05 | 0 / 10 | 10 / 10 | same | 11.38 | −12 to −19 pp (impossible) |

Selection on half A picked, in every pair, the candidate that never defers. Its weights are inflated by
the clinician model's error, so its half-A bound was the largest — the failure mode of attempt 1. On half B
the A2 guard rejected it at every η: the 95 % lower bound of E[min(ŵ (1+η)^−K, c)] was 1.60–1.67 at
η = 0.02 (it must be ≤ 1 under a correct clinician model), which implies a per-decision inflation of at
least 6–7 % for the doses this candidate favours — above every η in the protocol. Its robustness value
(η* = 0.066–0.077) is about the same size: the whole apparent gain is explained by the clinician model's
error, as Theorem 2 predicts. The clinician models here are fitted on 10,934 stays (half of attempt 2's
21,258), which plausibly increases their error.

**C2 / C3 — deployed policy.** No pair was certified, so all 10 deployed policies are the clinicians'
policy; Δ mortality is exactly 0 on MIMIC-IV test, eICU (57 hospitals) and eICU (all hospitals) —
non-inferior, not superior, by construction.

**Reading.** With four times more certification data the certificate still cannot be fooled: the guard
blocked an invalid selection in 10 of 10 cases. But the pre-registered selection rule never offered the
certificate a candidate that the guard would accept, so Amendment 2 says nothing about whether a
*deferring* candidate could be certified with ≈ 6,000 stays. That question is Amendment 3 (guard applied
during selection; post hoc, registered before it was run).
