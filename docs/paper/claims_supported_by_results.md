# Which claims the results support (run 1)

## Supported
- Unconstrained offline deep RL policies for fluids and vasopressors (DDQN, CQL, factored CQL, BCQ, IQL,
  AI Clinician) cannot be evaluated reliably on MIMIC-IV / eICU: their importance-sampling estimates
  rest on 1–5 effective patients.
- The proposed behaviour-anchored policy with certified deferral is evaluable (ESS 1,047 on MIMIC-IV
  test, 2,673 on eICU) and its 95 % CI excludes large harm: Δ mortality −0.52 % [−1.53, +0.44] and
  0.00 % [−0.68, +0.71].
- Its OOD rate (2.8 %) and extreme-dose rate (5.7 %) equal the clinicians' (3.3 %, 6.0 %).
- The original Eq. 1 reward mechanically penalises starting vasopressors (−1.88 vs −0.27 mean
  intermediate reward).
- eICU sepsis states are poorly covered by MIMIC-IV states (median n̂ = 1), driven largely by
  documentation differences.

## Not supported (do not write)
- "Our method reduces mortality" or "outperforms clinicians" — no CI excludes 0 in favour.
- "Contribution A / B / C improves the policy" — the ablation shows no measurable difference.
- Any single subgroup effect as a finding (e.g. septic shock −4.9 pp) — no CI yet, not pre-specified;
  run 2 adds the CIs.
- Rankings of the deterministic baselines by WIS/WDR — ESS 1–5.

Run 2 (same-estimator comparison, frontier, subgroup CIs) may change this list; it will be updated
from its report.
