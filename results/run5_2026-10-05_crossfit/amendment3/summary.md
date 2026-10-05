# Cross-fitted certification, guard applied in selection (Amendment 3, post hoc)

10 (fold, seed) pairs; certification halves of ≈ 6,074 stays.

## C1 — certificates

|   eta |   certified |   pairs |   mean_bound_pp |   best_bound_pp |   guard_fired |   changed_per_stay |
|------:|------------:|--------:|----------------:|----------------:|--------------:|-------------------:|
|  0.01 |           8 |      10 |          -3.638 |          -5.233 |             2 |             11.345 |
|  0.02 |           7 |      10 |          -2.849 |          -6.129 |             2 |             10.253 |
|  0.05 |           3 |      10 |          -0.037 |          -3.827 |             2 |              4.46  |

## C2 / C3 — deployed policies vs the clinicians (Δ mortality, pp; 95 % CI over patients and the (fold, seed) pairs)

| split    | estimator   |   dMort_pp |   lo_pp |   hi_pp |   P_better |   replicates | non_inferior(+1pp)   | superior   |
|:---------|:------------|-----------:|--------:|--------:|-----------:|-------------:|:---------------------|:-----------|
| test     | WDR         |      3.486 |  -5.599 |   9.738 |      0.276 |           10 | False                | False      |
| test     | FQE         |     -0.52  |  -1.079 |   0.044 |      0.967 |           10 | True                 | False      |
| eicu     | WDR         |     -1.696 |  -5.292 |   4.116 |      0.649 |           10 | False                | False      |
| eicu     | FQE         |     -1.362 |  -2.193 |  -0.524 |      0.997 |           10 | True                 | True       |
| eicu_all | WDR         |     -4.303 |  -9.802 |   4.879 |      0.827 |           10 | False                | False      |
| eicu_all | FQE         |     -1.301 |  -2.081 |  -0.517 |      0.997 |           10 | True                 | True       |