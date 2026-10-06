# G3 — Simulator experiment (method validation only)

Goal G3 of the [TNNLS roadmap](../TNNLS_ROADMAP.md). **Nothing in this document is clinical evidence.**
The simulator exists because on real data the value of a new policy can only be estimated; here every
policy can be run on fresh simulated patients, so its **true** mortality is known and the estimators,
the certificate (Theorems 1–2) and Contributions B–D can be checked against the truth.

Code: [`src/rlsepsis/sim/sepsis_sim.py`](../../src/rlsepsis/sim/sepsis_sim.py) (simulator),
[`pipeline/s13_simulator.py`](../../pipeline/s13_simulator.py) (experiment).

## Design — same structure as the clinical problem, not its numbers

| Element | Simulator |
|---|---|
| Decisions | every 4 h, horizon 18 steps, outcome +15 survive / −15 die |
| Actions | the same 5 × 5 grid (IV fluid bin × vasopressor bin), fluid 0–3 L per 4 h, vasopressor 0–0.40 mcg/kg/min |
| Hidden patient state | shock severity σ (natural recovery unless hypotension persists), volume status, fluid responsiveness (60 %), vasopressor sensitivity |
| Physiology | MAP falls with σ; fluid raises MAP only when hypovolaemic **and** responsive; vasopressors raise MAP; overload worsens SOFA without raising MAP; very high vasopressor doses raise lactate |
| Death | per-step hazard from hypotension, lactate, SOFA, overload, maximal vasopressor and age; intercept set so the clinicians' mortality is ≈ 27 % (as on MIMIC-IV) |
| Clinicians | stochastic, confounded by severity, sticky, rarely give the maximal vasopressor dose, and **give more fluid to hypotensive patients whatever their volume status** — the known room for improvement |
| Observed | MAP, lactate, SOFA, a noisy volume proxy, heart rate, shock index, age, step, previous doses, cumulative fluid (responsiveness and sensitivity hidden) |

Calibration (20,000 simulated patients each): clinicians 27.2 % mortality; a hand-written better policy
that withholds fluid from patients whose volume proxy indicates overload: 24.1 % — about 3 percentage
points of attainable improvement.

## Protocol (10 independent simulated datasets)
1. Train 10,000 / validation 3,000 / test 5,000 stays from the clinicians' policy.
2. Support models exactly as on the real data: calibrated clinician model π̂_b, coverage n̂
   (leave-own-stay-out), dead-end network.
3. Methods: clinicians (true π_b), behaviour cloning, Dueling DDQN, CQL α = 0.1, "+ A + B + C"
   (ensemble, bound-matched α, dose-aware), SPIBB-DQN, D at τ ∈ {1, 2, 3, 5, 10, 30}, and the certified D
   (Theorems 1–2, the Amendment-1 protocol). Deferred decisions are taken by the *true* clinician policy.
4. Truth: each policy's mortality on 20,000 fresh simulated patients.
5. Off-policy estimates on the test split (WIS, FQE, WDR; Δ vs the clinicians under the same estimator;
   bootstrap CIs) compared with the truth: error, CI coverage, Spearman rank correlation.
6. Certificate on fresh certification sets of 1,500 / 5,000 / 20,000 stays: validity (a certified policy
   must not be truly worse, rate ≤ δ = 0.05) and power (how often an improvement is certified).

## Results (10 simulated datasets, completed 2026-10-05)

Full tables: [`results/simulator/summary.md`](../../results/simulator/summary.md); figures:
[`figures/simulator/`](../../figures/simulator/) and paper Fig. 3. Δ = mortality difference to the
clinicians in percentage points (pp), negative = fewer deaths; mean over the 10 datasets (SD across
datasets in brackets). The clinicians' true mortality is 27.5 %.

### R1 — the τ frontier of D is real

| Policy | True Δ (pp) | WDR estimate (pp) | ESS |
|---|---:|---:|---:|
| D, τ = 30 | −0.41 (0.29) | −0.84 | 4,851 |
| D, τ = 10 | −1.43 (0.29) | −2.17 | 4,783 |
| D, τ = 5 | −2.55 (0.24) | −3.62 | 4,449 |
| D, τ = 3 | −3.61 (0.24) | −4.90 | 3,664 |
| D, τ = 2 | −4.51 (0.21) | −5.95 | 2,773 |
| D, τ = 1 | −5.69 (0.21) | −7.76 | 1,488 |
| CQL α = 0.1 | −8.24 (0.25) | −11.38 † | 6 |
| + A + B + C | −8.20 (0.23) | −8.41 † | 4 |
| SPIBB-DQN | −2.22 (0.26) | −2.74 † | 27 |
| Dueling DDQN | −1.24 (8.69) | +13.52 † | 3 |
| Behaviour cloning | +4.16 (0.86) | +4.18 † | 10 |

† ESS < 30. The true benefit of D grows monotonically as τ decreases, in every dataset, and its estimates
keep that order with thousands of effective patients. The frontier therefore does what G4 uses it for:
it maps how much improvement is available at each distance from the clinicians. The unconstrained
learners find larger true gains (≈ 8 pp) but cannot be evaluated reliably from the data (ESS 3–6) —
Dueling DDQN is estimated at +13.5 pp when it is truly −1.2 pp — which is why the paper flags every
estimate with ESS < 30 and does not rank such methods.

### R2 — off-policy estimates are biased by the clinician model, so their CIs are not enough

For D the WDR estimate is more favourable than the truth by 0.4–2.1 pp and its bootstrap CI covers the
true Δ in only 0–20 % of datasets (FQE: 0–10 %). The cause is visible in the clinicians' own row: the
true clinician policy, evaluated against the reference built from the *estimated* clinician model π̂_b,
reads −1.24 pp instead of 0. The error is a misspecified π̂_b (assumption A2), not sampling noise, so a
narrow CI does not protect against it. Rank agreement between truth and estimate across all 12 policies:
Spearman ρ = 0.63 for WDR (range 0.43–0.97 over datasets) and 0.77 for FQE. This is the motivation for
certifying with an explicit robustness parameter η (Theorem 2) instead of trusting OPE intervals.

### R3 — the certificate is valid at every setting; its power is governed by η

Fresh certification sets of 1,500 / 5,000 / 20,000 stays; δ = 0.05; family "deferral" = the Amendment-1
thresholds used on the real data; family "full" also allows no / light deferral.

| η | Family | Power at 1.5k / 5k / 20k stays | A2 guard fired | Mean true Δ when certified |
|---|---|---|---|---|
| 0 | full | 0 / 0 / 0 | 100 % | — |
| 0.01 | full | 50 % / 80 % / 80 % | 0–20 % | −4.8 to −5.8 pp |
| 0.01 | deferral | 0 / 0 / 40 % | 0–20 % | −0.2 pp |
| 0.02 | full | 0 / 10 % / 10 % | 0 % | −5.6 pp |
| 0.05 | both | 0 / 0 / 0 | 0 % | — |

- **Validity (Theorems 1–2).** 27 certificates were issued across all settings; **none** deployed a
  policy that is truly worse than the clinicians (required: ≤ δ = 5 %; the exact 95 % upper bound for
  0 / 27 is 10.5 %).
- **The guard works.** Without robustness (η = 0) the A2 falsification guard rejected the candidate in
  every dataset: with an estimated clinician model the unadjusted certificate is not trustworthy, and the
  guard detects it from the data.
- **Magnitude.** 3 of the 27 certified bounds promised slightly more benefit than the truth (by
  0.02–0.57 pp), all at η = 0.01, where the certificates' robustness value η* was only 0.010–0.016. This
  is consistent with Theorem 2: the size of the bound is guaranteed only when η is at least the true
  per-decision error of π̂_b.
- **Power.** The pre-registered real-data protocol (attempt 2: Amendment-1 deferral, η = 0.05) never
  certifies, even with 20,000 stays (mean bounds +0.86 / +0.27 / +0.07 pp at 1.5k / 5k / 20k), which
  reproduces the real-data outcome (0 of 5 seeds, bounds +0.37 to +1.04 pp at 1,519 stays). With η matched
  to the actual error of the clinician model (≈ 1–2 %), the certificate certifies large true gains. This
  motivated Amendment 2 (cross-fitting for 4 × more certification data, η = 0.02 primary), registered
  before it was run.

### What the simulator does and does not show
It validates the *method*: the frontier is a faithful map, OPE intervals alone are over-confident under
behaviour-model error, and the certificate never deployed a harmful policy while retaining power when η is
realistic. It says nothing about the size of real clinical benefit: the simulator was designed with a
known flaw in the simulated clinicians, and its numbers are never mixed with the MIMIC-IV / eICU results.

## Validation of the final certification rule (s20, run 2026-10-06)

Same 10 datasets, support models and learner as above; the 216-candidate grid of the final real-data
protocol; three rules compared on fresh certification sets of 1,500 / 5,000 / 20,000 stays: Amendment 2
(guard at the selected truncation on half B only), Amendment 3 (also in selection) and the final rule
(guard at the largest truncation c = 50 in selection and certification). Results:
[`results/simulator/final_rule/`](../../results/simulator/final_rule/).

| η | Power at 1.5k / 5k / 20k stays (final rule) | Truly worse deployed | True gain when certified |
|---|---|---|---|
| 0.01 | 50 % / 80 % / 80 % | 0 | −4.4 to −5.7 pp |
| **0.02 (primary)** | **50 % / 80 % / 90 %** | **0** | **−3.3 to −3.9 pp** |
| 0.05 | 20 % / 30 % / 100 % | 0 | −3.9 to −4.6 pp |

- **Validity:** 58 certificates, none truly worse; 2 bounds (both at η = 0.01) overstated the gain by
  0.57 pp.
- **No cost of the stricter guard here:** the three rules made identical decisions in every dataset — the
  simulated clinician model sees the previous dose, so the guard never needed to act.
- **The worst-case assumption is far too strong:** at the certified policies' changed decisions the largest
  ratio π_b / π̂_b exceeded 17 in every dataset (rare doses are always mis-estimated by some factor), yet no
  certificate deployed a worse policy — the proof needs only an average, outcome-weighted condition
  (Remark 7 of the theory).
