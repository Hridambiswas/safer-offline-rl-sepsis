# ④ Dead-end network Q_D

Following Fatemi et al. (NeurIPS 2021): a Q-network trained on the same data with reward −1 on the
death transition, 0 otherwise, γ = 1, double-DQN targets clamped to [−1, 0]. The output is
$Q_D(s,a) = -\sigma(\text{dueling QNet}(z))\in[-1,0]$, so $-Q_D(s,a)$ estimates the (optimistic) risk of
death after dose $a$.

**Safety filter.** Doses with $Q_D(s,a)\le-\delta$ are masked: $\mathcal A_{\text{safe}}(s) = \{a: Q_D(s,a) > -\delta\}$;
δ ∈ {0.5, 0.7, 0.8, 0.9} is chosen on validation FQE. If every dose is flagged, the least risky one is
used. Reported with and without the filter ("+ dead-end filter" row of the ablation).

## Achieved and known weakness
10,000 steps. Risk of the clinician's first-step dose predicts mortality with AUROC 0.514 (MIMIC-IV
test) and 0.617 (eICU); over **all** steps the AUROC is about 0.74. With γ = 1 and a hard target copy
every 1,000 steps, the death signal moves back one step per copy, so 10 copies do not reach the first
steps of an 18-step stay. 40,000 steps raise the first-step AUROC to 0.62 but make the risk estimates
more optimistic (mean risk 3 % vs 5 %) — see
[decision 0006](../decisions/0006-dead-end-network-training-length.md).
