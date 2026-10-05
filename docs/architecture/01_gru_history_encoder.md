# ① GRU history encoder

A sepsis patient is only partially observed at any single 4-h snapshot (labs are missing, trends
matter), so the state given to every learner is a learned summary of the history (Killian et al.
2020: sequential representations support better policies than snapshots).

## Input at step t
$$x_t = [\,\text{features}_t,\ m_t,\ \tau_t,\ a_{t-1}\,]\in\mathbb R^{3\cdot47+10} = \mathbb R^{151}$$
- 47 scaled features; $m_t\in\{0,1\}^{47}$ measured-this-window mask (whether a lab was ordered is
  itself informative); $\tau_t$ hours since each last measurement (capped at 72 h, scaled);
- one-hot fluid and vasopressor bins of the **preceding** window (a POMDP history contains past actions;
  the current action is never in the state).

## Network
Single-layer GRU, 64 units: $z_t = \mathrm{GRU}(x_t, z_{t-1})$, with three linear heads used only
for pre-training: next observation (47), death (1), SOFA (1).

## Pre-training loss (Eq. 16)
$$\mathcal L_{\text{enc}} = \big\|\hat x_{t+1} - x_{t+1}\big\|^2_{m_{t+1}} + \eta_1\,\mathrm{BCE}(\hat p_{\text{death}}, y) - \eta_2\,\mathrm{corr}(g(z_t), \mathrm{SOFA}_t)$$
reconstruction only on measured entries; acuity alignment as in Gao (2025); η₁ = 1.0, η₂ = 0.1;
Adam 1e-3, batch 64 stays, ≤ 100 epochs, early stopping on validation loss (patience 10).

After pre-training the encoder is **frozen**: it keeps RL training stable and gives Contribution B a
fixed space in which to measure data coverage.

## Achieved (full cohort)
21,258 training stays; best epoch 12; validation corr(g(z), SOFA) = 0.992
([training curve](../../figures/encoder/training_curve.png),
[history](../../results/training_logs/encoder/history.csv)).

Ablations planned: snapshot MLP (the original specification — the `X`-state baselines), stabilised
neural CDE (not implemented).
