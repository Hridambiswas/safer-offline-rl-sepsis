# Which claims the results support (after run 2, 2026-10-05)

## Supported
- Unconstrained offline deep RL policies for fluids and vasopressors (DDQN, CQL, factored CQL, BCQ, IQL,
  AI Clinician) cannot be evaluated reliably on MIMIC-IV / eICU: their importance-sampling estimates
  rest on 1–5 effective patients.
- The proposed behaviour-anchored policy with certified deferral is evaluable (ESS 1,047 on MIMIC-IV
  test, 2,673 on eICU) and excludes large harm (upper CI bounds +0.03 and −0.14 pp).
- Its OOD rate (2.8 %) and extreme-dose rate (5.7 %) equal the clinicians' (3.3 %, 6.0 %).
- The data support only a narrow band of deviation from practice: around 4–6 % of the clinicians' dosing
  probability (τ 2–3) before the effective sample size collapses (frontier).
- The original Eq. 1 reward mechanically penalises starting vasopressors (−1.88 vs −0.27 mean
  intermediate reward).
- eICU sepsis states are poorly covered by MIMIC-IV states (median n̂ = 1), driven largely by
  documentation differences.
- FQE is confounded by severity: it rates the naive "most frequent dose" policy 4.4 pp better than the
  clinicians on MIMIC-IV test — a reason not to rely on FQE alone.

## Not yet supported (do not write until the FQE-refit-aware CIs are in)
- "Our method reduces mortality": eICU −0.61 [−1.09, −0.14] excludes 0, but FQE re-fit noise of the same
  size (0.4–0.5 pp) is not in the CI; MIMIC-IV test −0.65 [−1.39, +0.03] touches 0.
- Any frontier point as a result (τ = 2–3 on eICU): computed on test, descriptive only.
- "Contribution A / B / C improves the policy": WDR CIs ±15–20 pp; FQE differences within its noise.

## Not supported
- Subgroup effects: with CIs, run 1's septic-shock signal (−4.9 pp) is gone (−0.64 [−2.28, +0.89]
  MIMIC-IV, −1.30 [−3.23, +0.57] eICU). Renal disease (−2.32 [−4.06, −0.48]) on MIMIC-IV is not
  replicated on eICU (−0.89 [−2.39, +0.62]) — one hit among 16 subgroups is expected by chance.
- Rankings of the deterministic baselines by WIS/WDR — ESS 1–5.
