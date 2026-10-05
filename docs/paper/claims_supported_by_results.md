# Which claims the results support (after run 3, 2026-10-05)

## Supported
- Unconstrained offline deep RL policies for fluids and vasopressors (DDQN, CQL, factored CQL, BCQ, IQL,
  AI Clinician) cannot be evaluated reliably on MIMIC-IV / eICU: their importance-sampling estimates rest
  on 1–5 effective patients and vary by 10–16 pp between seeds.
- The proposed behaviour-anchored policy with certified deferral is evaluable (ESS 1,047 MIMIC-IV test,
  2,673 eICU, 7,101 eICU all hospitals) and excludes clinically relevant harm: upper CI bounds
  +0.17, +0.22, +0.56 pp.
- Its point estimates favour it in both databases (P(better) 0.95 and 0.95) and in 31 of 32 subgroups,
  with OOD and extreme-dose rates equal to the clinicians'.
- Off-policy estimates in this setting have a re-fit noise 4–8 × larger than patient sampling;
  intervals that ignore it are too narrow (simulation coverage 67–94 % instead of 95 %).
- The data support only a narrow band of deviation from practice: a few percent of the clinicians' dosing
  probability before the effective sample size collapses (frontier).
- The original Eq. 1 reward mechanically penalises starting vasopressors (−1.88 vs −0.27 mean
  intermediate reward).
- eICU sepsis states are poorly covered by MIMIC-IV states (median n̂ = 1), driven largely by
  documentation differences.

## Not supported (do not write)
- "Our method reduces mortality": no interval excludes 0 (-0.70 [-1.55, +0.17] MIMIC-IV test, -0.72 [-1.66, +0.22] eICU).
- Any single frontier point (e.g. τ = 2 on MIMIC-IV test, -0.82 [-1.40, -0.26]): seven τ values were
  looked at on the test set.
- Any subgroup effect (one of 32 intervals excludes 0, as expected by chance).
- "Contribution A / B / C improves the policy": WDR CIs ±15–25 pp; FQE differences within noise.
- "FQE prefers doing nothing": the run-2 single-seed result (−4.4 pp) did not survive 5 seeds.
- Rankings of the deterministic baselines by WIS/WDR — ESS 1–5.
