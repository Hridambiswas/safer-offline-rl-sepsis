# 6. Contribution B — coverage-adaptive conservatism α(s)

Standard CQL uses one caution level α for every patient. The records contain thousands of "typical"
patients and only a handful of extremely sick ones; one level is either too timid for common patients
or too bold for rare ones. B makes caution depend on how much evidence exists for patients like this
one: **more caution where data are thin, less where data are rich**.

## Where it comes from
In the tabular analysis of CQL (Kumar et al. 2020, Thm. 3.2), with high probability
$$\hat V^\pi \le V^\pi - (I-\gamma P^\pi)^{-1}\big[\alpha D_{\mathrm{CQL}}(s) - \varepsilon(s)\big] \tag{6}$$
$$D_{\mathrm{CQL}}(s) = \sum_a \pi(a|s)\Big(\frac{\pi(a|s)}{\hat\pi_\beta(a|s)} - 1\Big) \ge 0,\qquad \varepsilon(s) = \mathbb{E}_{a\sim\pi}\Big[\frac{C_{r,T,\delta}R_{\max}}{(1-\gamma)\sqrt{|\mathcal{D}(s,a)|}}\Big] \tag{7}$$
The sampling error depends on the state but α does not, so a global α must be large enough for the
worst-covered state.

## Adaptive objective
$$\mathcal{L}_{\text{A-CQL}}(\theta) = \mathbb{E}_{(s,a)\sim\mathcal{D}}\Big[\alpha(s)\Big(\log\sum_{a'}\exp Q_\theta(s,a') - Q_\theta(s,a)\Big)\Big] + \mathcal{L}_{\mathrm{DQN}}(\theta) \tag{8}$$
Because α(s) depends only on the state, it factors out of the expectation over actions in the CQL
fixed-point iteration, so the tabular analysis carries through state by state.

## Proposition 2 (pointwise lower bound with minimal guaranteed pessimism — *to be proved in full*)
Let $\alpha^*(s) = \varepsilon(s)/D_{\mathrm{CQL}}(s)$ for states with $D_{\mathrm{CQL}}(s) > 0$.
1. If $\alpha(s) \ge \alpha^*(s)$ for all $s$, then $\hat V^\pi(s) \le V^\pi(s)$ for all $s$.
2. Global CQL achieves the same guarantee only with $\alpha \ge \max_s \alpha^*(s)$.
3. Because $(I-\gamma P^\pi)^{-1}$ has non-negative entries, the guaranteed underestimation margin
   under $\alpha(s) = \alpha^*(s)$ is pointwise no larger than under any valid global α.

*Idea.* The CQL value iteration becomes $V_{k+1}(s) = \hat{\mathcal B}^\pi V_k(s) - \alpha(s)D_{\mathrm{CQL}}(s)$;
its fixed point is $(I-\gamma P^\pi)^{-1}[R^\pi - \alpha(\cdot)D_{\mathrm{CQL}}(\cdot)]$ plus sampling error
bounded by $(I-\gamma P^\pi)^{-1}\varepsilon$. A non-negative bracket gives (1); (2) is its uniform
version; (3) follows from monotonicity of a non-negative matrix applied to a pointwise-smaller
non-negative vector.

## Practical estimator (Eq. 9)
Since $\alpha^*(s) \propto 1/\sqrt{|\mathcal D(s,\cdot)|}$:
$$\alpha(s) = \alpha_0\frac{u(s)}{\mathbb{E}_{s\sim\mathcal D}[u(s)]},\qquad u(s) = \mathrm{clip}\Big(\sqrt{\bar n/\hat n(s)},\ c_{\min},\ c_{\max}\Big) \tag{9}$$
normalised so the **average** caution equals the baseline α₀ = 0.1 (fair comparison). Two estimators of
$\hat n(s)$ were planned as an ablation: k-NN density in the frozen 64-d GRU embedding, and Q-ensemble
disagreement. The implementation adds a third, **bound-matched** variant that estimates α*(s) directly
(ε(s) with $|\mathcal D(s,a)| \approx \hat n(s)\hat\pi_b(a|s)$; α still depends on the state only).

![Fig. 3](../../figures/blueprint/fig3_alpha_shape.png)

**Status.** The proof of Proposition 2 is still a sketch (required for TNNLS — see
[docs/paper/tnnls_readiness.md](../paper/tnnls_readiness.md)). Implementation:
`density_alpha`, `bound_alpha` in [`src/rlsepsis/algos/q_learning.py`](../../src/rlsepsis/algos/q_learning.py);
coverage $\hat n(s)$ in [`src/rlsepsis/models/coverage.py`](../../src/rlsepsis/models/coverage.py)
(leave-own-stay-out, see [decision 0003](../decisions/0003-coverage-leave-own-stay-out.md)).
