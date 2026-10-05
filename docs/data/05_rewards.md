# Rewards

Three reward vectors per trajectory (transition t → t+1; the last transition carries the outcome):

| Reward | Definition | Used by |
|---|---|---|
| terminal-only | +15 survival / −15 death at the last transition, 0 elsewhere | all off-policy evaluation (γ_eval = 1 → value = 15(1 − 2·mortality)) and the dead-end network (as −1 at death) |
| original (Eq. 1) | terminal − 0.5 max(ΔSOFA, 0) − 0.1 max(65 − MAP_{t+1}, 0) − 0.2 (Lac_{t+1} − Lac_t) | prior-work baselines and the ablation rows before "+ A" |
| shaped (Eq. 5, Contribution A) | terminal + γΦ(s') − Φ(s), Φ(s) = −(0.5 SOFA + 0.2 Lac + 0.1 max(0, 65 − MAP)), Φ(terminal) = 0 | "+ A" and every later variant |

## Mechanism analysis (MIMIC-IV training split, 21,258 stays)

| Metric | Value |
|---|---|
| \|sum of intermediate terms\| > 15 (outweighs the outcome) | 0.65 % of stays |
| survivors whose original return is negative | 0.10 % |
| median \|sum of intermediate terms\| | 3.08 |
| mean intermediate reward when **starting** a vasopressor | −1.88 |
| mean intermediate reward when not starting (no vasopressor before) | −0.27 |
| corr(original return, survival) | 0.980 |
| corr(shaped return, survival) | 0.992 |

Because cardiovascular SOFA counts vasopressor use, Eq. 1 mechanically penalises starting a
vasopressor; potential-based shaping cannot change the optimal policy (Proposition 1). Figure:
[`figures/features/reward_terms.png`](../../figures/features/reward_terms.png); source table:
[`results/cohort/features/reward_analysis.csv`](../../results/cohort/features/reward_analysis.csv).
