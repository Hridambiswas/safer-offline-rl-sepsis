# Cross-fitted certification (Amendment 2)

10 (fold, seed) pairs; certification halves of ≈ 6,074 stays.

## C1 — certificates

|   eta |   certified |   pairs |   mean_bound_pp |   best_bound_pp |   guard_fired |   changed_per_stay |
|------:|------------:|--------:|----------------:|----------------:|--------------:|-------------------:|
|  0.01 |           0 |      10 |         -57.235 |         -59.739 |            10 |              11.38 |
|  0.02 |           0 |      10 |         -45.347 |         -47.777 |            10 |              11.38 |
|  0.05 |           0 |      10 |         -16.384 |         -19.266 |            10 |              11.38 |

## C2 / C3 — deployed policies vs the clinicians (Δ mortality, pp; 95 % CI over patients and the (fold, seed) pairs)

| split    | estimator   |   dMort_pp |   lo_pp |   hi_pp |   P_better |   replicates | non_inferior(+1pp)   | superior   |
|:---------|:------------|-----------:|--------:|--------:|-----------:|-------------:|:---------------------|:-----------|
| test     | WDR         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| test     | FQE         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu     | WDR         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu     | FQE         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu_all | WDR         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |
| eicu_all | FQE         |         -0 |      -0 |      -0 |          0 |           10 | True                 | False      |