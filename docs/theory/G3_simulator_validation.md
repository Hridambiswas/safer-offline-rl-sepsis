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

## Results
*(filled in from `results/<dataset>/simulator/summary.md` when the run completes)*
