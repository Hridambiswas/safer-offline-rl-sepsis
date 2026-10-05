# 0012 — The certificate exploited an imperfect clinician model; robust certificate and real deferral

*Date: 2026-10-05*

## Context
The first run of the pre-registered certificate (Theorem 1) certified all 5 seeds with impossible bounds
(mortality reductions of 46–75 pp guaranteed, baseline 27 %). Diagnostics on the validation split:
- per-decision importance ratio of any candidate averaged **1.02** instead of 1 (the identity
  E[ratio] = 1 holds only if the clinician model is the behaviour policy, assumption A2);
- cause: the clinician model's probability floor puts ~2.5 % of its mass on doses clinicians practically
  never give, so any policy avoiding them gets inflated ratios;
- D deferred only 0.3 % of decisions (coverage thresholds 0–2 neighbours were far too low), so the 2 %
  error compounded over ~11 steps; at τ = 0.3 the mean truncated trajectory weight was 2.4;
- selecting the best of 336 candidates on half A picked exactly those exploiting the error, and half B
  shares the same systematic error, so certification did not catch it.

## Decision
Amendment 1 to the analysis plan, registered before the second run: an η-robust certificate (Theorem 2;
weights deflated by (1 + η0)^(−K), η0 = 0.05), an A2 falsification guard (E[min(ŵ, c)] ≤ 1), and deferral
thresholds from training-data quantiles so that D changes few decisions. Attempt 1 is kept and reported as
a negative result.

## Consequence
The finding becomes part of the paper: high-confidence certificates built on an estimated behaviour policy
are only as robust as the number of decisions they change; certified deferral is what makes them robust
(Corollary 3), and the robustness value η* quantifies it.
