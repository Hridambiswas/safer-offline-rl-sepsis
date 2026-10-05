# 5. Contribution A — a policy-invariant reward

## The problem
The original reward gives small penalties every 4 hours (low blood pressure, worse SOFA, rising
lactate) and ±15 at the end. The small penalties can add up to **more** than the survival score, so
the model may learn to "fix the numbers" instead of keeping the patient alive. Example: MAP = 45 mmHg
for 12 h accumulates −0.1 × 20 × 3 = −6 from the MAP term alone; over 18 steps the intermediate terms
can exceed ±15 — and they are not of potential-based form, so they can change the optimal policy
(blueprint Fig. 2, recreated in [`figures/blueprint/fig2_map_penalty.png`](../../figures/blueprint/fig2_map_penalty.png)).

![Fig. 2](../../figures/blueprint/fig2_map_penalty.png)

## Definition 1 (clinical potential)
$$\Phi(s) = -\big(w_1\,\mathrm{SOFA}(s) + w_2\,\mathrm{Lac}(s) + w_3\max(0, 65-\mathrm{MAP}(s))\big),\qquad \Phi(s_{\text{terminal}}) = 0 \tag{4}$$
with $w_1, w_2, w_3 \ge 0$ (0.5, 0.2, 0.1 from the specification).

## New reward
$$R'(s,a,s') = R_{\text{terminal}}(s') + \gamma\Phi(s') - \Phi(s) \tag{5}$$

## Proposition 1 (policy invariance; Ng, Harada & Russell 1999)
For every policy π and state–action pair, $Q'^{\pi}(s,a) = Q^{\pi}(s,a) - \Phi(s)$, where $Q^\pi$
uses the terminal-only reward and $Q'^{\pi}$ uses $R'$. Hence both rewards have exactly the same
optimal policy.

*Proof sketch.* Along any trajectory ending at step $T$ the shaping terms telescope:
$\sum_{t=0}^{T-1}\gamma^t(\gamma\Phi(s_{t+1}) - \Phi(s_t)) = \gamma^T\Phi(s_T) - \Phi(s_0) = -\Phi(s_0)$,
using $\Phi(s_T) = 0$. The shaped return equals the original return minus $\Phi(s_0)$, which does not
depend on the actions; taking expectations gives the claim and $\arg\max_a$ is unchanged. ∎

**Interaction with CQL.** Shaping changes the reward scale $R_{\max}$ in the CQL bound, so the
effective α scale is reported alongside.

## What the data showed (run 1, MIMIC-IV training split)
- Intermediate terms outweigh the ±15 outcome in only **0.65 %** of stays (median |sum| 3.08).
- The original reward mechanically penalises *starting* a vasopressor (mean intermediate reward −1.88
  when starting vs −0.27 when not), because cardiovascular SOFA counts vasopressor use.
- Learned policies started vasopressors at MAP < 65 at the same rate with either reward (0.190 vs
  0.191): no behavioural effect was detected. See [results](../../results/README.md).

**Prior art to cite:** medR (Xu et al., arXiv 2602.03305, 2026) also uses potential functions for
reward engineering in clinical offline RL — see
[docs/literature/20_xu_2026_medr.md](../literature/20_xu_2026_medr.md).

Implementation: `rewards()` in [`src/rlsepsis/data/preprocess.py`](../../src/rlsepsis/data/preprocess.py).
