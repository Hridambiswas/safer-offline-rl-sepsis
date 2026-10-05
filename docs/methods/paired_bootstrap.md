# Paired bootstrap confidence intervals

- 500 resamples of **patients** (trajectories) with replacement.
- The resample indices depend only on the split (fixed seeds 11, 12, 13 for MIMIC-IV test, eICU, eICU
  all hospitals), so every method — and the clinician reference — is evaluated on **identical**
  resamples. Differences between methods are therefore paired: shared patient-sampling noise cancels.
- 95 % CI = 2.5th–97.5th percentiles of the resampled difference; P(better) = share of resamples in
  which the method beats the clinicians.
- Over the 5 training seeds, the reported point estimate and CI bounds are means.
- Subgroups (run 2): resampling **within** the subgroup, same scheme.

Limitation: the FQE fit itself is not refitted inside the bootstrap, so FQE CIs do not include model-
fitting uncertainty (the spread over seeds partly reflects it).
