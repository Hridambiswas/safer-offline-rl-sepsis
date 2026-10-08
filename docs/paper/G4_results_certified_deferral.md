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

## Amendment 3 — guard applied during selection (secondary, post hoc; run 2026-10-05)

Plan: [Amendment 3](analysis_plan_G4.md) (registered after Amendment 2's fold-1 results, before running);
code: `pipeline/s15_crossfit_guarded.py` (the s14 fold models, not retrained).

**Certificates.** Excluding (candidate, c) pairs whose half-A guard exceeds 1 left 1,319–1,500 of 1,512
pairs eligible — the guard rarely fires on half A at small truncation levels. 8 / 7 / 3 of the 10 pairs
were certified at η = 0.01 / 0.02 / 0.05 (18 certificates); 2 pairs at each η were blocked by the half-B
guard. Of the 7 certificates at η = 0.02, 6 are for candidates without deferral (τ = 1–2, n_min = 0,
margin = 0, ≈ 11.3 changed decisions per stay, c = 5–10; bounds −1.7 to −3.6 pp) and 1 for a deferring
candidate (fold 2 seed 2: margin 1.54, 0.53 changed decisions per stay, c = 50; bound −0.86 pp).

**Held-out evaluation (once).** The 7 certified policies are not evaluable: ESS 2–328 on MIMIC-IV test
(6 of 7 below 50) and 1–61 on eICU; WDR point estimates range from −5.2 to +26.1 pp on MIMIC-IV test.
Combined over the 10 pairs (3 of which deployed the clinicians' policy): MIMIC-IV test WDR +3.49 pp
[−5.60, +9.74] — **not non-inferior** by the pre-registered margin; eICU WDR −1.70 [−5.29, +4.12];
FQE −0.52 [−1.08, +0.04] (test) and −1.36 [−2.19, −0.52] (eICU), but FQE is biased for policies that
change most decisions (simulator: coverage ≤ 10 %).

## Diagnostic — inverting the pre-registered guard (s16; run 2026-10-05)

Code: `pipeline/s16_guard_diagnostic.py` (committed before running; the local check below was added after
its first run and is post hoc). Results: `results/run5_2026-10-05_crossfit/diagnostic/`.

A2(η) is one assumption about each fold's clinician model. Amendment 2's guard — its selected candidate and
truncation, on half B, pre-registered — rejects A2(η) at level 0.05; it is non-increasing in η, so the
smallest η it does not reject, η_L, is a **95 % lower confidence bound on the clinician model's
per-decision error**. A certificate is trustworthy only if its robustness value η* exceeds that error.

| | fold 1 | fold 2 |
|---|---|---|
| η_L per seed (pre-registered test, inverted) | 0.070–0.078 | 0.075–0.080 |
| Amendment 3 certificates (all η) | 10 | 8 |
| η* of those certificates | 0.012–0.055 | 0.016–0.051 |
| surviving η* > η_L (global A2, as Theorem 2 is stated) | **0** | **0** |
| surviving the local check (post hoc: η* above the candidate's own inverted guard) | 0 | 1 |

- **No certificate survives Theorem 2 as stated.** Every robustness value is below the clinician-model
  error that the pre-registered test establishes at 95 %. The certified bounds (−0.4 to −4.5 pp) are the
  clinician model's error, not a treatment effect — which the held-out evaluation does not contradict.
- **Why the half-A guard let them through.** The guard's power depends on the truncation level: at small c,
  min(ŵ, c) hides the inflation of the weights. Amendment 2 chose c = 50 and the guard fired; Amendment 3
  could pick c = 3–10, where it does not. The guard should be evaluated at the largest truncation level
  whatever c the bound uses — it tests the same null hypothesis with the most power.
- **The one locally consistent certificate.** Theorem 2's proof uses A2(η) only on the decisions a
  candidate changes. For the deferring candidate of fold 2 seed 2 (95 % of decisions deferred on MIMIC-IV
  test), its own guard rejects only η < 0.0025, below its η* = 0.047. One local survivor among 10 pairs at
  δ = 0.05 is what chance alone produces (expected ≤ 0.5 false certificates), and its held-out evaluation
  is uninformative (ESS 10 on MIMIC-IV test, 4 on eICU). It is not evidence of benefit.

## Overall G4 conclusion (attempts 1–2, Amendments 2–3, diagnostic)

1. Across every pre-registered analysis, **no improvement over the clinicians is certified**; the deployed
   policy of the confirmatory analyses is the clinicians' policy, non-inferior by construction.
2. The certificate cannot be fooled when it is used as designed: in Amendment 2 the guard blocked 10 / 10
   invalid selections. Its weak point is the clinician model: on MIMIC-IV its per-decision error is at
   least 7–8 % (95 %), which is more than any certificate built on it tolerates.
3. Two practical rules follow and belong in the method: evaluate the guard at the largest truncation level,
   and deploy a certificate only if its robustness value exceeds the inverted guard η_L. Better-specified
   clinician models — the bottleneck — are the route to certifiable improvement.

## Clinician-model study (s17; choice pre-specified by validation log-likelihood)

| Model | Inputs | Validation NLL | Accuracy | P(repeat previous dose): model vs observed | Inverted guard η_L (non-deferring reference) |
|---|---|---|---|---|---|
| V0 (used until Amendment 3) | GRU state z | 1.556 | 47.7 % | 0.384 vs 0.566 | 0.0625 |
| V2 | z + previous dose | 1.324 | 58.5 % | 0.553 vs 0.566 | 0.0075 |
| **V5 (chosen)** | z + previous dose + features + mask, 5-member ensemble | **1.287** | **59.2 %** | 0.548 vs 0.566 | **≤ 0.0025** |

The old clinician model never saw the previous dose directly and was under-confident on the most common
decision — repeating it. That is the error the inverted guard measured (≥ 7 % per decision in the folds).

## Final protocol (Amendment 4) — confirmatory (run 2026-10-06)

Plan: [final protocol](analysis_plan_G4.md) (committed 12:51 IST, before the run); code:
`pipeline/s18_final_certification.py`; results: `results/run6_2026-10-06_final/`.

**F1 — 0 of 10 pairs certified at η = 0.02 (and 0 at 0.01 and 0.05).** The guard passed for all 216
candidates in all 10 pairs: the data no longer reject the clinician model. Selection chose the most
conservative candidates (τ = 10–30; n_min at the 90th, margin at the 95th training percentile;
0.02–0.05 changed decisions per stay). Their half-B certificates (6,074 stays) state that they are at most
**+0.13 to +0.20 pp worse** than the clinicians — the tightest bounds of any analysis, but no improvement
(robustness value η* = 0: not certified even at η = 0).

**F2 / F3 — deployed policy = the clinicians' policy in every pair**: Δ = 0 on MIMIC-IV test, eICU and
eICU all hospitals (non-inferior, not superior, by construction).

**Where the candidates would act (s19, descriptive, MIMIC-IV test).** 0.13–0.46 % of decisions (1–4 % of
stays), in stable, well-covered states (median SOFA 1 vs 5 overall, MAP 80 vs 76 mmHg, vasopressor
running 41 % vs 23 %), shifting towards slightly lower vasopressor doses.

## Summary of all certification analyses

| Analysis | Clinician model | Guard | Certification stays | Certified | Bound on Δ mortality (pp) |
|---|---|---|---|---|---|
| Attempt 1 | old | none | 1,519 | 5 / 5 (invalid) | −75 to −46 (impossible) |
| Attempt 2 (Amendment 1) | old | selected c, half B | 1,519 | 0 / 5 | +0.37 to +1.04 |
| Amendment 2 (cross-fit) | old | selected c, half B | 6,074 | 0 / 10 | guard blocked 10 / 10 |
| Amendment 3 (post hoc) | old | selected c, halves A + B | 6,074 | 7 / 10 | −3.6 to −1.7, none robust (η* ≤ 0.055 < η_L 0.070–0.080) |
| **Final (Amendment 4)** | **corrected (V5)** | **c = 50, halves A + B** | **6,074** | **0 / 10** | **+0.13 to +0.20** |

**Conclusion (final).** No improvement over the clinicians is certifiable on MIMIC-IV with ≈ 6,000
certification stays. Every earlier "certificate" was an artefact of the clinician model's error, and the
certificate's own diagnostics found it. With that error removed, the method behaves as designed and
certifies only non-inferiority within 0.2 pp for policies that change a few decisions in a hundred stays.

## Re-evaluation with the corrected clinician model (s21–s22; adopted for the manuscript on 2026-10-08)

All off-policy estimates of runs 3–4 used the original clinician model. s21 re-evaluated every saved
policy with the corrected model (V5), changing nothing else; s22 rebuilt D anchored to the corrected model
(same Q-ensembles and settings). Results: `results/run7_2026-10-06_corrected_ope/`.

- **Unconstrained methods — conclusions unchanged.** The 16 learned policies rest on at most 17 effective
  patients (test) and 3 (eICU); every 95 % interval includes 0; point estimates move a lot (e.g. Dueling
  DDQN +18.8 → +4.6 pp on test) but remain uninformative.
- **D's original frontier was an artefact of the shared model error.** D anchored to the old model and
  evaluated with it appeared to rest on 560–4,238 effective patients; evaluated with the corrected model
  the same policies rest on 7–15 — they were close to the old model, not to the clinicians.
- **D re-anchored to the corrected model:** estimable down to τ = 1 (1,360–5,415 effective patients);
  estimated Δ mortality −0.14 to −0.79 pp (MIMIC-IV test) and −0.02 to −1.90 pp (eICU) for τ ≥ 1, CIs
  excluding 0 at τ = 1–5 (test) and 2–5 (eICU) — of the size of the WDR bias measured in the simulator and
  not certifiable (final protocol); the τ selected on validation: −0.20 [−0.49, +0.09] (test),
  −0.44 [−1.01, +0.13] (eICU).

Two manuscript versions were prepared for the authors: A (original clinician model for the method
comparison and frontier) and B (corrected model throughout, D re-anchored; the old-model results and the
artefact table in the supplement). The authors chose B on 2026-10-08 — one clinician model throughout,
and the frontier claims of A do not survive a better clinician model. B is now `paper/manuscript/`;
A remains in the repository history.
