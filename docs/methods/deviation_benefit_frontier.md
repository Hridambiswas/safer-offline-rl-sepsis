# Deviation–benefit frontier of Contribution D (run 2, goal G4)

The validation lower-bound criterion picks the τ closest to the clinicians, because its CI is the
narrowest. That hides the real question: **how far from the clinicians can the data still certify an
improvement?**

The frontier evaluates the final method at fixed temperatures τ ∈ {0.3, 1, 2, 3, 5, 10, 30} (smaller τ
= stronger pull towards the Q-values, further from practice), with κ, δ and n_min as selected on
validation for each seed. For every τ it reports:

- **TV distance** from the clinicians (share of their dosing probability moved elsewhere);
- Δ mortality vs the clinicians' policy (WDR and FQE, same estimator) with 95 % CIs;
- ESS, OOD and dead-end rates.

It is **descriptive**: τ is never chosen from it (the test sets are only evaluated, never used for
selection). Methods: entries `frontier_tau*` in
[`pipeline/s07_train_policies.py`](../../pipeline/s07_train_policies.py); report section and figure in
[`pipeline/s09_report.py`](../../pipeline/s09_report.py).
