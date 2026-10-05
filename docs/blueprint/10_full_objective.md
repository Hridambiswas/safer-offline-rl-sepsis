# 8. The full proposed method

All ideas combined into one training objective — correct scoring (A), caution that depends on the
evidence (B) and on how far a dose is from what doctors did (C):

$$\mathcal L(\theta) = \underbrace{\mathbb E_{(s,a,s')\sim\mathcal D}\big[(Q_\theta(s,a) - R'(s,a,s') - \gamma(1-d)Q_{\bar\theta}(s',a^*))^2\big]}_{\text{learn from outcomes (A)}} + \underbrace{\mathbb E_{(s,a)\sim\mathcal D}\Big[\alpha(s)\Big(\log\sum_{a'}e^{Q_\theta(s,a')+d(a',a)} - Q_\theta(s,a)\Big)\Big]}_{\text{adaptive (B), dose-aware (C) caution}} \tag{14}$$

with $R'$ from Eq. 5 and $a^* = \arg\max_{a'}Q_\theta(s',a')$. The recommended dose is chosen cautiously
from the ensemble, among doses the safety filter allows:

$$\pi(s) = \arg\max_{a\in\mathcal A_{\text{safe}}(s)}\big[\bar Q(s,a) - \kappa\,\sigma_Q(s,a)\big],\qquad \bar Q = \tfrac1M\textstyle\sum_m Q_m,\ \sigma_Q = \mathrm{std}_m Q_m \tag{15}$$

## Added in the implementation: Contribution D (certified deferral)
The final decision rule is behaviour-anchored: $\pi(a|s) \propto \hat\pi_b(a|s)\exp(S(s,a)/\tau)$ over safe
doses, with $S = \bar Q - \kappa\sigma_Q$ — the closed form of the KL-regularised objective (Eq. 11 with
$\mathcal R(\mu) = -\mathrm{KL}(\mu\|\hat\pi_b)$). It **defers** to the clinician unless the state is covered
($\hat n(s) \ge n_{\min}$) and the best safe dose beats the clinician's expected score. τ and $n_{\min}$
maximise the validation 95 % lower confidence bound of the improvement. See
[docs/architecture/06_decision_rule_and_certified_deferral.md](../architecture/06_decision_rule_and_certified_deferral.md).
