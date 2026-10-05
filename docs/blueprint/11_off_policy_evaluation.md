# 10.1 Off-policy evaluation (OPE)

We cannot test the model on patients. Statistical methods estimate "how would patients have done if
doctors had followed the model?" from the records.

Let $\pi_e$ be the model's policy (greedy with probability $1-\epsilon$, ε = 0.01) and $\hat\pi_b$ the
clinicians' policy (calibrated neural classifier, probability floor $10^{-3}$). For test stay $i$
with return $G_i$, the importance ratio is $\rho^{(i)}_{0:t} = \prod_{k=0}^t \pi_e(a_k|s_k)/\hat\pi_b(a_k|s_k)$.

**Weighted importance sampling** (Precup et al. 2000):
$$\hat V_{\mathrm{WIS}} = \frac{\sum_i\rho^{(i)}_{0:T_i-1}G_i}{\sum_i\rho^{(i)}_{0:T_i-1}},\qquad \mathrm{ESS} = \frac{(\sum_i\rho^{(i)})^2}{\sum_i(\rho^{(i)})^2} \tag{18}$$
A small effective sample size means the estimate rests on very few patients; it is always reported.

**Fitted Q-Evaluation** (Le et al. 2019):
$$Q_{k+1} = \arg\min_Q\mathbb E_{\mathcal D}\Big[\big(Q(s,a) - r - \gamma\textstyle\sum_{a'}\pi_e(a'|s')Q_k(s',a')\big)^2\Big],\qquad \hat V_{\mathrm{FQE}} = \mathbb E_{s_0}\textstyle\sum_a\pi_e(a|s_0)Q_K(s_0,a) \tag{19}$$

**Weighted doubly robust** (Thomas & Brunskill 2016), with $w^{(i)}_t = \rho^{(i)}_{0:t}/\sum_j\rho^{(j)}_{0:t}$, $w^{(i)}_{-1} = 1/n$:
$$\hat V_{\mathrm{WDR}} = \sum_i\sum_t\gamma^tw^{(i)}_tr^{(i)}_t - \sum_i\sum_t\gamma^t\big(w^{(i)}_t\hat Q(s^{(i)}_t,a^{(i)}_t) - w^{(i)}_{t-1}\hat V(s^{(i)}_t)\big) \tag{20}$$

**Uncertainty.** 95 % bootstrap CIs (500 resamples over patients) and 5 seeds. All OPE on the original
**terminal-only** return so policies trained with different rewards share one scale. The implementation
evaluates with γ_eval = 1, so values convert exactly to estimated mortality (V = 15(1 − 2p)).

**Implementation upgrades (run 2):** paired comparison with the clinicians' policy under the *same*
estimator, ESS-reliability flags, subgroup CIs — see [docs/methods](../methods). Code:
[`src/rlsepsis/eval/ope.py`](../../src/rlsepsis/eval/ope.py).
