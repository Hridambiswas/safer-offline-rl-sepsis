# ⑦ Fitted Q-Evaluation network

Evaluation-only network (blueprint Sect. 10.1, Eq. 19), refitted for every policy, seed and split:
- input: GRU state and raw snapshot features concatenated (`ZX`, 64 + 47);
- `ResidualMLP(·, 256, layers=2)` + linear 25 outputs;
- terminal-only reward, γ_eval = 1; target $r + \gamma\sum_{a'}\pi_e(a'|s')Q_k(s',a')$;
- Adam 3e-4, batch 512, 10,000 steps (2,000 for validation selection); the target is refreshed every
  max(25, steps/40) steps so the outcome propagates through all 18 steps (≥ 40 backups).

Outputs $\hat Q$ and $\hat V = \sum_a\pi_e\hat Q$ for every step, used by FQE (value at the first step),
WDR (control variate) and CVaR. Run 2 also fits FQE once per split for the clinicians' policy
$\hat\pi_b$ — the same-estimator reference ([docs/methods/same_estimator_comparison.md](../methods/same_estimator_comparison.md)).
