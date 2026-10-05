# Off-policy evaluation

Three estimators of the undiscounted terminal-only return (γ_eval = 1), so a value $V$ converts
exactly to estimated mortality $p = (15 - V)/30$:

- **WIS** — weighted importance sampling with the calibrated clinician model as behaviour policy;
  unbiased in the limit but high-variance when the policy deviates from practice.
- **FQE** — fitted Q-evaluation: a network regresses the policy's value; low variance, biased by
  function approximation; no importance weights.
- **WDR** — weighted doubly robust: WIS with FQE as a control variate.

Deterministic policies are evaluated as ε-greedy (ε = 0.01); stochastic policies (Ours, SPIBB,
clinicians) with their own probabilities. Definitions and equations:
[docs/blueprint/11_off_policy_evaluation.md](../blueprint/11_off_policy_evaluation.md); code:
[`src/rlsepsis/eval/ope.py`](../../src/rlsepsis/eval/ope.py).

Sanity checks built into every report: "Always max dose" must be estimated as harmful (run 1:
43.5 % MIMIC-IV, 64.0 % eICU vs 27.0 % / 21.5 % observed), and the clinicians compared with
themselves must give Δ = 0 (run 2).
