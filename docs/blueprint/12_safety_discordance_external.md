# 10.2–10.4 Safety, discordance and external validation

## 10.2 Safety metrics
- **CVaR_q** (average outcome of the worst q fraction of patients): $\mathrm{CVaR}_q(G) = \mathbb E[G\mid G\le\mathrm{VaR}_q(G)]$, q = 0.1.
- **Out-of-distribution rate:** share of recommendations with $\hat\pi_b(a|s) < 0.01$.
- **Extreme-dose rate:** share of recommendations of the highest vasopressor bin.
- **Dead-end avoidance** (Fatemi et al. 2021): share of recommendations, in states flagged high-risk,
  that the dead-end network marks as likely unrecoverable.

The implementation computes every rate as an **expectation under π** (a stochastic policy cannot hide
unsafe mass behind a safe mode) and adds dose distance and the TV distance to the clinicians.

## 10.3 Clinician discordance (severity-adjusted)
For each test step, $\delta_t = |f^{\text{human}}_t - f^{\text{AI}}_t| + |v^{\text{human}}_t - v^{\text{AI}}_t|$.
Because sicker patients receive more unusual doses (Liu et al. 2021):
$$\mathrm{logit}\Pr(\text{death}_i) = \beta_0 + \beta_1\bar\delta_i + \beta^\top x_i \tag{21}$$
with $x_i$ = baseline SOFA, lactate, age, Charlson, ventilation. Report $\beta_1$ with 95 % CI and the
adjusted mortality-vs-deviation curve — generated from data, never drawn.

The implementation adds an OVISS-style concordance analysis (Kalimouttou et al., JAMA 2025: IPTW
pooled logistic regression, E-values, falsification by shuffled recommendations) and
guideline-anchored counterfactual audits ("toxic mimicry", Ren & Liao, AMIA 2026).

## 10.4 External validation
Train on MIMIC-IV only; apply unchanged to eICU (same features and bin edges); repeat OPE, safety and
discordance. The implementation evaluates two eICU versions: hospitals that document IV fluids
(primary, 57 of 197 hospitals) and all hospitals (sensitivity).
