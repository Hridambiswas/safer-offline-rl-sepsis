# 7. Contribution C — dose-distance-aware conservatism

Standard CQL treats the 25 doses as 25 unrelated boxes: "a little more fluid than the doctor gave" is
as unknown as "the maximum of both drugs". C tells the model the distance between doses, so it is
mildly cautious about nearby doses and strongly cautious about far-away ones.

## Dose distance
With $a = (f, v)$ on the 5 × 5 grid:
$$d(a,a') = \lambda_f|f-f'| + \lambda_v|v-v'|,\qquad \lambda_f,\lambda_v \ge 0 \tag{10}$$

## Derivation from the general CQL family
Kumar et al. write CQL as
$$\min_Q\max_\mu\ \alpha\big(\mathbb E_{s\sim\mathcal D,a\sim\mu}[Q(s,a)] - \mathbb E_{(s,a)\sim\mathcal D}[Q(s,a)]\big) + \mathcal R(\mu) + \mathcal L_{\mathrm{DQN}}(Q) \tag{11}$$
Choosing $\mathcal R(\mu) = -D_{\mathrm{KL}}(\mu\|\rho)$ gives $\mu^*(a'|s) \propto \rho(a'|s)\exp Q(s,a')$ and the
penalty $\log\sum_{a'}\rho(a'|s)\exp Q(s,a')$; standard CQL is $\rho$ = uniform. We take a prior centred
on the clinician's dose $a$ that places **more** weight on distant doses:
$$\rho_\lambda(a'|s,a) = \frac{\exp d(a',a)}{\sum_b \exp d(b,a)} \tag{12}$$
which yields the dose-aware penalty
$$\mathcal R_{\text{dose}}(s,a) = \log\sum_{a'}\exp\big(Q_\theta(s,a') + d(a',a)\big) - Q_\theta(s,a)\ (+\text{const.}) \tag{13}$$

## Properties
- $\lambda_f = \lambda_v = 0$ recovers standard CQL exactly.
- The gradient pushes $Q(s,a')$ down with weight $\mu^*(a'|s) \propto \exp(Q(s,a') + d(a',a))$: of two
  doses that look equally good, the one further from clinical practice is penalised more.
- Separate $\lambda_f, \lambda_v$ let vasopressor jumps (more acutely dangerous) be penalised more.

![Fig. 4](../../figures/blueprint/fig4_dose_prior.png)

Fig. 4 (recreated, values identical to the PDF): share (%) of the push-down per dose when all doses
look equally good and the clinician gave (F2, V1), λf = 0.5, λv = 1. Standard CQL would put 4 % on
every cell.

**Status.** The lower-bound argument for a Q-dependent μ* with this prior must still be written out
(blueprint "still to verify"). λ is tuned on validation FQE only. Implementation: `dose_distance` and
the `dose_aware` branch of `train_q` in [`src/rlsepsis/algos/q_learning.py`](../../src/rlsepsis/algos/q_learning.py).
