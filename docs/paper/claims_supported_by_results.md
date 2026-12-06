# Which claims the results support (after runs 3–4, the simulator and the proofs; 2026-10-05)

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
- **Theorems 1–2 (proved):** certified deferral deploys a policy worse than the clinicians' with
  probability ≤ δ, for any selection rule, also when the clinician model has per-decision error ≤ η;
  deferral increases the tolerated error (Corollary 3). Validity checked in a 3-step MDP (0 % wrong
  certifications) and in the simulator (0 of 27 certificates deployed a truly worse policy; 0 of 58 under the final rule).
- **Pre-registered (attempt 2):** no improvement can be certified from 1,519 certification stays (0 of 5
  seeds; bounds +0.37 to +1.04 pp); the deployed policy is the clinicians', non-inferior on MIMIC-IV test
  (+0.02 [−0.31, +0.37] pp) and eICU (+0.13 [−0.19, +0.44] pp).
- **Negative result (attempt 1):** an HCPI-style certificate built on an estimated behaviour policy can be
  gamed by selection when the policy does not defer (impossible certified gains of 46–75 pp).
- **Simulator (method validation only):** the τ frontier of D is monotone in every dataset; WDR overstates
  D's benefit by 0.4–2.1 pp because of clinician-model error, and its CIs cover the truth in ≤ 20 % of
  datasets; the certificate's power depends on η (η = 0.01: 50–80 %; η = 0.02: ≤ 10 %; η = 0.05: 0 %).
- **Cross-fitted certification (Amendment 2, pre-registered):** with 6,074 certification stays, 0 of 10
  pairs certified; the guard blocked the selected non-deferring candidate in 10 / 10.
- **The clinician model is the bottleneck (Corollary 6, inverted guard):** with 95 % confidence its
  per-decision error is ≥ 0.070–0.080 on the doses a non-deferring policy favours; no Amendment 3
  certificate (robustness values ≤ 0.055) is robust to it.
- **Final protocol (confirmatory, pre-registered):** with the corrected clinician model the guard passes for
  all 216 candidates; 0 of 10 pairs certified; the most conservative deferral policies are certified to be at
  most +0.13 to +0.20 pp worse than the clinicians (non-inferiority within 0.2 pp, no improvement).
- **The cause of every earlier certificate:** the old clinician model ignored the previous dose (predicted
  repeating it at 38 % of decisions vs 57 % observed); giving it the previous dose lowers the inverted guard
  from 0.0625 to ≤ 0.0025.
- **Propositions 2–3 (proved, tabular CQL evaluation):** B attains the CQL lower bound with average
  instead of worst-case caution; C keeps the bound and concentrates pessimism on far-from-practice doses.

## Not supported (do not write)
- "Our method reduces mortality": no interval excludes 0 (-0.70 [-1.55, +0.17] MIMIC-IV test, -0.72 [-1.66, +0.22] eICU).
- Any single frontier point (e.g. τ = 2 on MIMIC-IV test, -0.82 [-1.40, -0.26]): seven τ values were
  looked at on the test set.
- Any subgroup effect (one of 32 intervals excludes 0, as expected by chance).
- "Contribution A / B / C improves the policy": WDR CIs ±15–25 pp; FQE differences within noise.
- "FQE prefers doing nothing": the run-2 single-seed result (−4.4 pp) did not survive 5 seeds.
- Rankings of the deterministic baselines by WIS/WDR — ESS 1–5.
- "Certified improvement over clinicians": nothing has been certified in any pre-registered analysis;
  the 18 Amendment 3 certificates (post hoc) are not robust to the clinician-model error the data
  establish, and the one that passes a local check (1 of 10 pairs) is what chance produces at δ = 0.05.
- The frontier points whose CIs exclude 0 (τ = 30 and τ = 2 on MIMIC-IV) as evidence of benefit: in the
  simulator WDR overstates D's benefit by 0.4–1.4 pp in exactly this range.
- The size of a certified bound when η is below the clinician model's true error: in the simulator 3 of
  27 bounds at η = 0.01 overstated the true gain (by ≤ 0.57 pp).
- Any simulator number as clinical evidence.
