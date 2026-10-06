# Final protocol (Amendment 4): improved clinician model, final rule, fresh folds

10 (fold, seed) pairs; certification halves of ≈ 6,074 stays.

## C1 — certificates

|   eta |   certified |   pairs |   mean_bound_pp |   best_bound_pp |   guard_fired |   changed_per_stay |
|------:|------------:|--------:|----------------:|----------------:|--------------:|-------------------:|
|  0.01 |           0 |      10 |           2.576 |           0.117 |             0 |              4.011 |
|  0.02 |           0 |      10 |           0.167 |           0.132 |             0 |              0.034 |
|  0.05 |           0 |      10 |           0.258 |           0.175 |             0 |              0.034 |

## C2 / C3 — deployed policies vs the clinicians (Δ mortality, pp; 95 % CI over patients and the (fold, seed) pairs)

| split    | estimator   |   dMort_pp |   lo_pp |   hi_pp |   P_better |   replicates | non_inferior(+1pp)   | superior   |
|:---------|:------------|-----------:|--------:|--------:|-----------:|-------------:|:---------------------|:-----------|
| test     | WDR         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| test     | FQE         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu     | WDR         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu     | FQE         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu_all | WDR         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu_all | FQE         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |