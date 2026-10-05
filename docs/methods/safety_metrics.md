# Safety metrics

All rates are expectations under the evaluation policy π_e — a stochastic policy cannot hide unsafe
probability mass behind a safe most-likely dose ([`src/rlsepsis/eval/safety.py`](../../src/rlsepsis/eval/safety.py)).

| Metric | Definition | Better |
|---|---|---|
| CVaR₀.₁ | mean FQE value of the worst 10 % of patients | higher |
| OOD rate | $\mathbb E_s\sum_a\pi_e(a|s)\,\mathbb 1[\hat\pi_b(a|s) < 0.01]$ — doses clinicians practically never give in this state | lower |
| Extreme-dose rate | probability of the highest vasopressor bin | lower |
| Dead-end rate | in high-risk states (top 20 % of clinician-action risk), probability of doses with $Q_D \le -\delta$ | lower |
| Dose distance | $\mathbb E\sum_a\pi_e(a|s)(|f-f_{\text{clin}}| + |v - v_{\text{clin}}|)$ | closeness to practice |
| TV from clinicians (run 2) | $\mathbb E_s\tfrac12\sum_a|\pi_e(a|s) - \hat\pi_b(a|s)|$ — share of the clinicians' dosing probability moved elsewhere | x-axis of the frontier |
| Agreement | share of steps where the recommended dose equals the charted dose | — |
| β₁ (Eq. 21) | severity-adjusted log-odds of death per unit of mean dose deviation | — |
