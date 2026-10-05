# 4.3 Conservative Q-Learning (CQL) — the replicated baseline

CQL (Kumar et al., NeurIPS 2020) adds a penalty that pushes **down** the Q-values of all actions
(weighted towards those that look best) and pushes **up** the Q-value of the action the doctor
actually took:

$$\mathcal{L}_{\mathrm{CQL}}(\theta) = \alpha\,\mathbb{E}_{(s,a)\sim\mathcal{D}}\Big[\underbrace{\log\sum_{a'\in\mathcal{A}}\exp Q_\theta(s,a')}_{\text{soft maximum over all doses}} - Q_\theta(s,a)\Big] + \mathcal{L}_{\mathrm{DQN}}(\theta) \tag{3}$$

Kumar et al. prove that, for large enough α, the learned value is a **lower bound** on the true value:
the model can only under-promise.

## Replicated architecture and hyperparameters

| Setting | Value |
|---|---|
| Network | MLP, 3 hidden layers of 256 units, ReLU, residual connections; 25 outputs |
| Conservatism α | 0.1 |
| Optimiser | Adam, learning rate 1e-4, batch size 256 |
| Discount γ | 0.99 |
| Target network | hard update every 1,000 steps |
| Library | PyTorch (cross-checked against d3rlpy DiscreteCQL in the plan) |
| Seeds | 5; report mean ± s.d. |

Unspecified in the original specification, fixed and documented: 20,000 training steps, checkpoint
selection on validation FQE every 4,000 steps, KNN imputation, the exact 47 features
([configs/default.yaml](../../configs/default.yaml)).
