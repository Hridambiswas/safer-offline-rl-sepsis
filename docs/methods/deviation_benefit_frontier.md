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

## Run 3 result (seed-combined CIs — current)

| τ | MIMIC-IV test Δ WDR [95 % CI] | eICU Δ WDR [95 % CI] | ESS (test / eICU) |
|---|---|---|---|
| 30 | -0.29 [-0.52, -0.05] | -0.16 [-0.49, +0.16] | 1,023 / 4,238 |
| 10 | -0.35 [-0.95, +0.24] | -0.44 [-1.09, +0.21] | 1,031 / 3,730 |
| 5 | -0.42 [-0.96, +0.15] | -0.69 [-1.40, +0.02] | 1,031 / 2,748 |
| 3 | -0.67 [-1.48, +0.15] | -1.48 [-3.45, +0.51] | 892 / 1,562 |
| 2 | -0.82 [-1.40, -0.26] | -5.02 [-15.37, +6.96] | 560 / 738 |
| 1 | -0.55 [-3.50, +1.85] | -8.65 [-24.40, +11.83] | 45 / 39 |
| 0.3 | +0.67 [-9.22, +11.68] | -17.97 [-49.40, +22.88] | 3.5 † / 2.6 † |

With the spread between seeds included, the large eICU effects at τ ≤ 2 dissolve (between-seed sd
8–14 pp): they came from one or two seeds. On MIMIC-IV test only τ = 2 excludes 0
(-0.82 [-1.40, -0.26]), one of seven τ values looked at on the test set — hypothesis-generating,
not a result. The robust finding is the shape: the evidence supports moving only a few percent of the
clinicians' dosing probability.

## Run 2 result (CIs without re-fit noise — superseded)

| τ | moved from clinicians (TV) | MIMIC-IV test Δ WDR [95 % CI] | ESS | eICU Δ WDR [95 % CI] | ESS |
|---|---|---|---|---|---|
| 30 | 0.7 % | −0.25 [−0.73, +0.27] | 1,024 | −0.05 [−0.48, +0.41] | 4,238 |
| 10 | 1.4 % | −0.31 [−0.92, +0.31] | 1,031 | −0.34 [−0.77, +0.11] | 3,730 |
| 5 | 2.4–2.6 % | −0.38 [−0.93, +0.23] | 1,031 | −0.58 [−1.10, −0.08] | 2,748 |
| 3 | 3.8–4.0 % | −0.63 [−1.32, +0.06] | 892 | −1.37 [−2.62, −0.39] | 1,562 |
| 2 | 5.4–5.8 % | −0.78 [−1.58, +0.05] | 560 | −4.91 [−8.61, −0.44] | 738 |
| 1 | 10–11 % | −0.50 [−3.35, +1.23] | 45 | −8.54 [−14.67, +0.44] | 39 |
| 0.3 | 27–28 % | +0.72 [−10.57, +13.86] | 3.5 † | −17.86 [−27.98, +4.13] | 2.6 † |

**Reading.** The data support moving about 4–6 % of the clinicians' dosing probability before the
effective sample size collapses; inside that band the estimated benefit grows with deviation, outside it
the estimates are uninformative. Figures: [frontier_test](../../figures/results/frontier_test.png),
[frontier_eicu](../../figures/results/frontier_eicu.png). This table was computed on the test sets and is
not used to choose τ; it motivates a better **validation** selection rule (the validation set has only
3,037 stays, so its lower bound favours the most conservative τ) and the FQE-refit-aware CIs of
[decision 0011](../decisions/0011-fqe-refit-noise.md).
