# ⑥ Decision rule and certified deferral (Contribution D)

## Blueprint rule (Eq. 15)
$$\pi(s) = \arg\max_{a\in\mathcal A_{\text{safe}}(s)}\big[\bar Q(s,a) - \kappa\,\sigma_Q(s,a)\big]$$
κ ∈ {0, 0.5, 1, 2} and δ chosen on validation FQE (`greedy_actions`).

## Final rule — behaviour-anchored policy with certified deferral (`anchored_policy`)
1. Pessimistic score $S(s,a) = \bar Q(s,a) - \kappa\,\sigma_Q(s,a)$.
2. Safe doses $\mathcal A_{\text{safe}} = \{a: Q_D(s,a) > -\delta\}$.
3. Behaviour-anchored policy $\pi(a|s)\propto\hat\pi_b(a|s)\exp(S(s,a)/\tau)$ on $\mathcal A_{\text{safe}}$ —
   the closed-form solution of the KL-regularised objective (Eq. 11 with $\mathcal R(\mu) = -\mathrm{KL}(\mu\|\hat\pi_b)$);
   it keeps importance ratios bounded, so OPE stays reliable.
4. **Certified deferral:** follow the clinician ($\pi = \hat\pi_b$) unless the data cover the state
   ($\hat n(s)\ge n_{\min}$) **and** the best safe dose beats the clinician's expected score:
   $\max_{a\in\mathcal A_{\text{safe}}}S(s,a) - \sum_a\hat\pi_b(a|s)S(s,a) > \text{margin}$.

τ ∈ {1, 3, 10} and $n_{\min}$ ∈ {0, q₁₀, q₂₅ of training n̂} maximise the **validation 95 % lower
confidence bound** of the improvement over the clinicians (WDR, paired bootstrap).

## What run 1 showed
The lower-bound criterion always picked the setting closest to the clinicians (τ = 10 or 3): it has
the narrowest CI. The final policy is therefore safe (Δ mortality −0.52 % [−1.53, +0.44] on MIMIC-IV
test, ESS 1,047) but nearly identical to the clinician model. Run 2 adds the **τ frontier**
(τ ∈ {0.3, 1, 2, 3, 5, 10, 30}) to show how far from the clinicians the data can certify an
improvement — goal G4 of the [TNNLS roadmap](../paper/tnnls_roadmap.md). Turning this rule into a
theorem with a non-inferiority guarantee is goal G1.
