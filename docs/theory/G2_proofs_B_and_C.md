# G2 — Complete proofs for Contributions B and C

Goal G2 of the [TNNLS roadmap](../TNNLS_ROADMAP.md). The blueprint stated Proposition 2 (B) as a
sketch and left the lower bound of C "to be written out". Both are proved here in the tabular
policy-evaluation setting of Kumar et al. (2020, Sect. 3.1), the same setting as their Theorems 3.1–3.2;
deep networks approximate these results. The algebra is checked numerically on random MDPs in
[`tests/test_propositions_tabular.py`](../../tests/test_propositions_tabular.py).

## 1. Setting

Finite states $\mathcal S$ and actions $\mathcal A$, discount $\gamma \in [0,1)$, rewards in
$[-R_{\max}, R_{\max}]$. Dataset $\mathcal D$ with counts $|\mathcal D(s,a)|$, empirical behaviour
$\hat\pi_\beta(a\mid s) = |\mathcal D(s,a)|/|\mathcal D(s)|$, empirical reward $\hat r$ and transition
$\hat T$, and empirical Bellman operator
$(\hat{\mathcal B}^\pi Q)(s,a) = \hat r(s,a) + \gamma \sum_{s'} \hat T(s'\mid s,a) \sum_{a'} \pi(a'\mid s') Q(s',a')$.
For a fixed evaluation policy $\pi$ with $\operatorname{supp}\pi(\cdot\mid s) \subseteq \operatorname{supp}\hat\pi_\beta(\cdot\mid s)$, write
$V(s) = \sum_a \pi(a\mid s) Q(s,a)$, $P^\pi$ for the state transition matrix under $\pi$, and
$(\mathcal B^\pi V)(s) = \sum_a \pi(a\mid s)\,[r(s,a) + \gamma\sum_{s'} T(s'\mid s,a) V(s')]$.

**Concentration (Kumar et al. 2020, as assumed there).** With probability $\ge 1-\delta$, for all
$(s,a) \in \mathcal D$ and every $V$ with $\|V\|_\infty \le R_{\max}/(1-\gamma)$:
$$\big|(\hat{\mathcal B}^\pi V)(s) - (\mathcal B^\pi V)(s)\big| \le \varepsilon(s) := \sum_a \pi(a\mid s)\,\frac{C_{r,T,\delta}\,R_{\max}}{(1-\gamma)\sqrt{|\mathcal D(s,a)|}}.$$

Everything below holds on this event.

## 2. Contribution B — coverage-adaptive conservatism

State-dependent CQL policy evaluation (Eq. 8 of the blueprint, with the push-down distribution equal to
the evaluated policy, as in Kumar et al.'s Theorem 3.2):
$$\hat Q^{k+1} = \arg\min_Q\ \mathbb E_{s\sim\mathcal D}\Big[\alpha(s)\big(\mathbb E_{a\sim\pi}Q(s,a) - \mathbb E_{a\sim\hat\pi_\beta}Q(s,a)\big)\Big] + \tfrac12\,\mathbb E_{(s,a)\sim\mathcal D}\big[(Q(s,a) - \hat{\mathcal B}^\pi \hat Q^k(s,a))^2\big].$$

**Lemma B1 (closed-form update).** For $(s,a)$ with $\hat\pi_\beta(a\mid s) > 0$,
$$\hat Q^{k+1}(s,a) = \hat{\mathcal B}^\pi \hat Q^k(s,a) - \alpha(s)\Big(\frac{\pi(a\mid s)}{\hat\pi_\beta(a\mid s)} - 1\Big),\qquad \hat V^{k+1}(s) = (\hat{\mathcal B}^\pi \hat V^k)(s) - \alpha(s)\,D(s),$$
$$D(s) = \sum_a \pi(a\mid s)\Big(\frac{\pi(a\mid s)}{\hat\pi_\beta(a\mid s)} - 1\Big) = \chi^2\big(\pi(\cdot\mid s)\,\|\,\hat\pi_\beta(\cdot\mid s)\big) \ge 0.$$

*Proof.* With empirical state frequency $\hat d(s)$, the objective is a sum of independent quadratics in
$Q(s,a)$: $\hat d(s)\big[\alpha(s)(\pi(a\mid s) - \hat\pi_\beta(a\mid s))Q(s,a) + \tfrac12\hat\pi_\beta(a\mid s)(Q(s,a) - \hat{\mathcal B}^\pi\hat Q^k(s,a))^2\big]$.
Setting the derivative to zero gives the first identity — $\alpha(s)$ is a constant within each
state's term, which is exactly why a state-dependent weight leaves the analysis intact. Averaging
over $a \sim \pi(\cdot\mid s)$ gives the second. Finally
$D(s) = \sum_a \pi^2/\hat\pi_\beta - 1 = \sum_a (\pi - \hat\pi_\beta)^2/\hat\pi_\beta \ge 0$. ∎

**Proposition 2 (pointwise lower bound with minimal guaranteed pessimism).** Assume $D(s) > 0$ for all
$s$ and let $\alpha^*(s) = \varepsilon(s)/D(s)$. Let $\hat V^\pi$ be the fixed point of the update.
1. If $\alpha(s) \ge \alpha^*(s)$ for all $s$, then $\hat V^\pi(s) \le V^\pi(s)$ for all $s$.
2. A constant $\alpha$ satisfies the condition of (1) if and only if $\alpha \ge \max_s \alpha^*(s)$.
3. The guaranteed underestimation margin
   $m(\alpha) = (I - \gamma P^\pi)^{-1}(\alpha \circ D - \varepsilon) \ge 0$ satisfies
   $m(\alpha^*) = 0 \le m(\bar\alpha\mathbf 1)$ pointwise for every valid constant $\bar\alpha$, with strict
   inequality at every state from which a state with $\bar\alpha > \alpha^*(s)$ is reachable under $\pi$.

*Proof.* By Lemma B1 and the contraction of $\hat{\mathcal B}^\pi$, the fixed point satisfies
$\hat V = \hat{\mathcal B}^\pi \hat V - \alpha\circ D$, while $V^\pi = \mathcal B^\pi V^\pi$. Subtracting,
$$\hat V - V^\pi = \underbrace{(\hat{\mathcal B}^\pi - \mathcal B^\pi)\hat V}_{=:e,\ |e| \le \varepsilon} + \gamma P^\pi(\hat V - V^\pi) - \alpha\circ D,$$
so $(I-\gamma P^\pi)(\hat V - V^\pi) = e - \alpha\circ D$ and
$$\hat V - V^\pi = (I-\gamma P^\pi)^{-1}(e - \alpha\circ D) \le (I-\gamma P^\pi)^{-1}(\varepsilon - \alpha\circ D),$$
because $(I-\gamma P^\pi)^{-1} = \sum_{t\ge0}\gamma^t (P^\pi)^t$ has non-negative entries and $e \le \varepsilon$
elementwise. (1) If $\alpha(s) \ge \alpha^*(s)$ then $\varepsilon(s) - \alpha(s)D(s) \le 0$ for every $s$,
so the right-hand side is $\le 0$. (2) For constant $\alpha$, $\varepsilon(s) - \alpha D(s) \le 0\ \forall s$
iff $\alpha \ge \varepsilon(s)/D(s)\ \forall s$. (3) $\alpha^*\circ D - \varepsilon = 0$, hence $m(\alpha^*) = 0$;
for a valid constant, $\bar\alpha D - \varepsilon \ge 0$ elementwise, so $m(\bar\alpha\mathbf 1) \ge 0$, and it
is strictly positive wherever a positive entry is reachable, since all entries of
$(I-\gamma P^\pi)^{-1}$ on reachable pairs are positive. ∎

**Corollary B2 (average instead of worst-case caution — the practical estimator).** The bound-matched
estimator uses the shape of $\alpha^*$ and fixes only the average caution:
$\hat\alpha(s) = \alpha_0\, u(s)/\mathbb E_{s\sim\mathcal D}[u(s)]$ with $u = \operatorname{clip}(\alpha^*/\mathbb E[\alpha^*],\, c_{\min},\, c_{\max})$.
Then the condition of Proposition 2 holds iff
$$\alpha_0 \ \ge\ \mathbb E[u]\cdot \max_s \frac{\alpha^*(s)}{u(s)},$$
which, without clipping ($u \propto \alpha^*$), is $\alpha_0 \ge \mathbb E_{s\sim\mathcal D}[\alpha^*(s)]$. Global CQL
needs $\alpha \ge \max_s \alpha^*(s)$. Since $\alpha^* \propto 1/\sqrt{|\mathcal D(s,\cdot)|}$, its maximum over
sparsely covered states can exceed its mean by orders of magnitude, so B attains the same pointwise
guarantee with far less total pessimism.

*Proof.* $\hat\alpha(s) \ge \alpha^*(s)\ \forall s$ iff $\alpha_0 \ge \mathbb E[u]\,\alpha^*(s)/u(s)\ \forall s$. With
$u = \alpha^*/\mathbb E[\alpha^*]$, $\mathbb E[u] = 1$ and $\alpha^*(s)/u(s) = \mathbb E[\alpha^*]$. ∎

In the implementation the density variant uses $u(s) = \operatorname{clip}(\sqrt{\bar n/\hat n(s)}, 0.25, 4)$
(the $1/\sqrt n$ law of $\varepsilon$ with $D$ treated as constant), and the bound-matched variant
estimates $\varepsilon(s)$ with $|\mathcal D(s,a)| \approx \hat n(s)\,\hat\pi_\beta(a\mid s)$ and $D(s)$ with
$\pi = \operatorname{softmax} Q(s,\cdot)$ (`bound_alpha`); both then normalise to $\alpha_0 = 0.1$, so the
guarantee holds when $\alpha_0$ exceeds the (unknown) constant of Corollary B2 — as for every CQL
variant, $\alpha$ is a hyper-parameter in practice.

## 3. Contribution C — dose-distance-aware conservatism

For a data point $(s, a_i)$ the penalty is
$\alpha(s)\big[\log\sum_{a'}\rho_\lambda(a'\mid a_i)\,e^{Q(s,a')} - Q(s,a_i)\big]$ with
$\rho_\lambda(a'\mid a_i) \propto e^{d(a',a_i)}$, $d(a',a) = \lambda_f|f'-f| + \lambda_v|v'-v|$. Its derivative
with respect to $Q(s,\cdot)$ pushes down along
$$\mu^*(a\mid s,a_i) = \frac{\rho_\lambda(a\mid a_i)\,e^{Q(s,a)}}{\sum_{a'}\rho_\lambda(a'\mid a_i)\,e^{Q(s,a')}},$$
the closed-form maximiser of $\mathbb E_{a\sim\mu}[Q(s,a)] - \mathrm{KL}(\mu\,\|\,\rho_\lambda(\cdot\mid a_i))$
(Eq. 11 with $\mathcal R(\mu) = -\mathrm{KL}(\mu\|\rho_\lambda)$). Averaging over the clinicians' actions in
state $s$ gives the effective push-down distribution
$$\bar\mu(a\mid s) = \sum_{a_i}\hat\pi_\beta(a_i\mid s)\,\mu^*(a\mid s,a_i).$$
As in Kumar et al.'s analysis of CQL(R), $\bar\mu$ is held fixed within an iteration.

**Lemma C1 (closed-form update).** With push-down $\bar\mu$,
$$\hat Q^{k+1}(s,a) = \hat{\mathcal B}^\pi\hat Q^k(s,a) - \alpha(s)\Big(\frac{\bar\mu(a\mid s)}{\hat\pi_\beta(a\mid s)} - 1\Big),\qquad \hat V^{k+1}(s) = (\hat{\mathcal B}^\pi\hat V^k)(s) - \alpha(s)\,D_{\bar\mu}(s),$$
$$D_{\bar\mu}(s) = \sum_a \pi(a\mid s)\Big(\frac{\bar\mu(a\mid s)}{\hat\pi_\beta(a\mid s)} - 1\Big).$$

*Proof.* Identical to Lemma B1 with $\pi$ replaced by $\bar\mu$ in the penalty term. ∎

**Proposition 3 (lower bound for the dose-aware soft policy).** Let $\pi = \bar\mu$ (the policy implied
by the dose-aware regulariser) and assume $D(s) = \chi^2(\bar\mu(\cdot\mid s)\,\|\,\hat\pi_\beta(\cdot\mid s)) > 0$.
1. $D_{\bar\mu}(s) = \chi^2(\bar\mu\|\hat\pi_\beta) \ge 0$.
2. If $\alpha(s) \ge \varepsilon(s)/\chi^2(\bar\mu(\cdot\mid s)\|\hat\pi_\beta(\cdot\mid s))$ for all $s$, then
   $\hat V^{\bar\mu}(s) \le V^{\bar\mu}(s)$ for all $s$.
3. (Allocation.) When the Q-values of two doses are equal, the ratio of the push-down they receive
   from a data point with clinician dose $a_i$ is $e^{d(a',a_i) - d(a'',a_i)}$: farther doses are
   penalised exponentially more, vasopressor distance weighted by $\lambda_v$ and fluid distance by
   $\lambda_f$ (blueprint Fig. 4).
4. (Reduction.) $\lambda_f = \lambda_v = 0$ gives $\rho$ uniform, $\bar\mu = \operatorname{softmax}Q$, and
   Proposition 3 reduces to Kumar et al.'s Theorem 3.2 (and to Proposition 2 with a state-dependent α).

*Proof.* (1) With $\pi = \bar\mu$, $D_{\bar\mu} = \sum_a \bar\mu^2/\hat\pi_\beta - 1 = \chi^2 \ge 0$ (Lemma B1).
(2) Proposition 2's proof applies verbatim with $D$ replaced by $D_{\bar\mu}$ (Lemma C1).
(3) $\mu^*(a'\mid s,a_i)/\mu^*(a''\mid s,a_i) = \frac{\rho(a'\mid a_i)}{\rho(a''\mid a_i)}e^{Q(s,a')-Q(s,a'')}$; with
equal $Q$ this is $e^{d(a',a_i) - d(a'',a_i)}$. (4) A uniform $\rho$ makes $\mu^*$ independent of $a_i$ and
equal to $\operatorname{softmax}Q(s,\cdot)$. ∎

**Corollary C2 (B and C together).** For the full objective (Eq. 14) the pointwise lower bound holds
for $\pi = \bar\mu$ whenever $\alpha(s) \ge \varepsilon(s)/\chi^2(\bar\mu_s\|\hat\pi_{\beta,s})$; Corollary B2 applies
with $\alpha^*(s) = \varepsilon(s)/\chi^2(\bar\mu_s\|\hat\pi_{\beta,s})$.

## 4. Scope and honest limits
- The results are for policy **evaluation** with a fixed push-down distribution — the scope of Kumar et
  al.'s Theorems 3.1–3.2. With policy improvement the learned policy changes each iteration; the
  guarantee then applies to the final policy evaluated at its own fixed point.
- $\varepsilon(s)$ contains the unknown concentration constant $C_{r,T,\delta}$, so in practice $\alpha_0$
  remains a hyper-parameter; B fixes the **shape** of the caution, C its **allocation across doses**.
- The bound-matched estimator approximates $D(s)$ with $\pi = \operatorname{softmax}Q$ rather than
  $\bar\mu$; with C active the two coincide only when $\lambda = 0$.
- Empirically (runs 1–3) neither B nor C produced a measurable change in estimated outcomes on
  MIMIC-IV/eICU; their role in the paper is the guarantee (B: same safety with less pessimism; C: safety
  concentrated on far-from-practice doses) and the simulator check of G3.

## References
- A. Kumar, A. Zhou, G. Tucker, S. Levine. Conservative Q-learning for offline reinforcement learning.
  NeurIPS 2020 (Theorems 3.1, 3.2; Sect. 3.2 CQL(R)).
