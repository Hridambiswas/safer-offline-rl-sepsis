# Paired bootstrap confidence intervals

- 500 resamples of **patients** (trajectories) with replacement.
- The resample indices depend only on the split (fixed seeds 11, 12, 13 for MIMIC-IV test, eICU, eICU
  all hospitals), so every method — and the clinician reference — is evaluated on **identical**
  resamples. Differences between methods are therefore paired: shared patient-sampling noise cancels.
- 95 % CI = 2.5th–97.5th percentiles of the resampled difference; P(better) = share of resamples in
  which the method beats the clinicians.
- Over the 5 training seeds, the reported point estimate and CI bounds are means.
- Subgroups (run 2): resampling **within** the subgroup, same scheme.

## Seed-combined intervals (run 3, decision 0011)
The bootstrap holds each FQE fit fixed. Re-fitting FQE (and re-training the policy) changes the
estimate, so run 3 combines both sources:

- each evaluation seed k re-fits FQE for the policy **and** for the clinician reference (seed k);
  single-policy methods (naive rules, clinicians, behaviour cloning) are evaluated under all 5 seeds;
- patient sampling: replicates are paired across seeds, so the replicate of the seed mean is
  $\bar\Delta^{(b)} = \frac1K\sum_k\Delta_k^{(b)}$;
- between seeds: $s^2/K$ with $s^2 = \mathrm{var}_k(\Delta_k)$, carried by a Student-t draw with K − 1 d.f.;
- interval: percentiles of $\bar\Delta^{(b)} + \sqrt{s^2/K}\;t_{K-1}$; P(better) = share above 0.

Coverage in simulation ([`tests/test_combine_seeds_coverage.py`](../../tests/test_combine_seeds_coverage.py)):
95.5–97.1 % for re-fit sd 0–0.8, where the old interval (mean of per-seed bootstrap CIs) covers
95.3 → 67.6 %. On the real data the between-seed sd of the final method's Δ is
0.65–0.87 pp vs a patient-sampling sd of
0.10–0.20 pp. Code: `combine_seeds` in
[`src/rlsepsis/eval/ope.py`](../../src/rlsepsis/eval/ope.py).
