# ② Q-ensemble with a factored dueling head

## Body — the specification's residual MLP
`ResidualMLP(in_dim, hidden=256, layers=3, LayerNorm)`: input projection + 2 residual blocks
(LayerNorm → Linear → ReLU, added to the stream) + output LayerNorm.

## Heads ([`models/networks.py`](../../src/rlsepsis/models/networks.py))

| Head | Output | Used by |
|---|---|---|
| `plain` | 25 linear outputs | CQL replication (spec) |
| `dueling` | $V(z) + A(z,a) - \bar A$ | Dueling DDQN (Raghu 2017), dead-end network |
| `factored` | $Q_m(s,f,v) = V_m(z) + A^{\text{fluid}}_m(z,f) + A^{\text{vaso}}_m(z,v) + A^{\text{int}}_m(z,f,v)$ (Eq. 17) | Factored CQL (Tang 2022) and all "Ours" variants |

Each advantage is mean-centred. The interaction term $A^{\text{int}}$ (L2 weight decay 1e-3) keeps the
model unbiased when fluid and vasopressor effects are not additive; Factored CQL (Tang 2022) is the
same head without it.

## Ensemble
`QEnsemble`: M = 5 heads with different initialisations, each trained on its **own bootstrapped
mini-batch** every step (An et al. 2021). Targets use double Q-learning: $a^* = \arg\max_{a'}Q_m(s',a')$
from the online member, evaluated by its target copy; hard target update every 1,000 steps.

The ensemble provides $\bar Q = \frac1M\sum_m Q_m$ and $\sigma_Q = \mathrm{std}_m Q_m$ for the pessimistic
score $S = \bar Q - \kappa\sigma_Q$ (Eq. 15) and the ensemble-std variant of Contribution B.

## Training loss per member (Eq. 14)
TD error + α(s) × (dose-aware) CQL penalty + interaction weight decay; Adam 1e-4, batch 256,
20,000 steps, gradient clipping 10, checkpoint selection on validation FQE every 4,000 steps
([`train_q`](../../src/rlsepsis/algos/q_learning.py)).
