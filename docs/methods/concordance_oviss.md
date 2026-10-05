# Concordance analysis (OVISS-style)

Modelled on the OVISS reinforcement-learning study (Kalimouttou et al., *JAMA* 2025), which reported
lower adjusted odds of hospital mortality when vasopressin initiation matched the learned rule (OR 0.81
[0.73–0.91]). For every 4-h step of the held-out cohorts, care is **concordant** when the clinician's
dose equals the policy's dose (exact 5 × 5 bin; "near" = within one bin).

1. Propensity of concordance from time-varying severity (SOFA, lactate, MAP, HR, ventilation, fluid
   balance, previous vasopressor) and baseline factors (age, sex, Charlson, step) → stabilised inverse
   probability weights, truncated at the 1st/99th percentile.
2. Weighted pooled logistic regression of death on concordance plus the same covariates (doubly
   robust), cluster-robust standard errors by patient; eICU adds hospital fixed effects.
3. E-value (VanderWeele & Ding 2017) for the odds ratio (common outcome: RR ≈ √OR).
4. **Falsification:** recommendations shuffled across patients at the same time step must show no
   association (placebo OR ≈ 1).

## Run 1
CQL (OR 0.78 [0.71, 0.85]), DDQN (0.71) and Factored CQL (0.83) show lower adjusted mortality when care
matched them on MIMIC-IV test, with placebo ORs 0.94–0.98; Ours (final) shows OR 1.11 with a placebo
of 1.12, i.e. no specific signal (it mostly matches what clinicians do anyway). E-values 1.2–1.7:
modest unmeasured confounding could explain any of these associations. Code:
[`pipeline/s10_concordance.py`](../../pipeline/s10_concordance.py).
