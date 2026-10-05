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
