# Hyperparameters

Every value lives in [`configs/default.yaml`](../../configs/default.yaml) and follows the blueprint.
Values marked † were selected on the **validation** split only.

| Group | Parameter | Value |
|---|---|---|
| MDP | window / horizon | 4 h; t₀ − 24 h … t₀ + 48 h (≤ 18 steps); min 3 steps |
| | γ (training) / γ_eval | 0.99 / 1.0 |
| | reward | ±15 terminal; w_SOFA 0.5, w_lactate 0.2, w_MAP 0.1, MAP target 65 |
| Split | MIMIC-IV | 70 / 10 / 20 by patient |
| Encoder | GRU hidden | 64 |
| | lr / batch / epochs / patience | 1e-3 / 64 / ≤ 100 / 10 |
| | η_death / η_SOFA | 1.0 / 0.1 |
| Q-network | hidden × layers | 256 × 3, LayerNorm, residual |
| | ensemble M | 5 |
| | lr / batch / steps | 1e-4 / 256 / 20,000 |
| | target update / selection | every 1,000 / every 4,000 steps on validation FQE † |
| | interaction weight decay | 1e-3 |
| CQL | α₀ | 0.1 |
| | c_min / c_max (Eq. 9) | 0.25 / 4.0 |
| | k (coverage) | 20 |
| | λ_fluid / λ_vaso (Eq. 10) | 0.5 / 1.0 |
| Decision rule | κ grid † | {0, 0.5, 1, 2} |
| | δ grid † | {0.5, 0.7, 0.8, 0.9} |
| | τ grid † (D) | {1, 3, 10}; frontier {0.3, 1, 2, 3, 5, 10, 30} (descriptive) |
| | n_min grid † (D) | {0, q₁₀, q₂₅ of training n̂} |
| Clinician model | hidden / lr / epochs / patience / floor | 128 / 1e-3 / ≤ 200 / 15 / 1e-3 |
| Dead-end | steps | 10,000 |
| Baselines | BCQ threshold / IQL expectile, temperature / AI Clinician clusters | 0.3 / 0.7, 3.0 / 750 |
| Evaluation | ε (greedy policies) | 0.01 |
| | bootstrap / FQE steps / selection FQE steps | 500 / 10,000 / 2,000 |
| | CVaR q / OOD threshold / high-risk quantile | 0.1 / 0.01 / 0.8 |
| | min ESS for a reliable WIS/WDR | 30 |
| Seeds | | 0, 1, 2, 3, 4 |
