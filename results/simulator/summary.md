# Simulator experiment — method validation only

10 independent simulated datasets; clinicians' true mortality 27.5 %. Δ = mortality difference to the clinicians in percentage points (negative = fewer deaths).

## Methods: truth vs off-policy estimates (MIMIC-like test split)

| method     |   true_dMort |   true_sd |   WDR_est |   FQE_est |   WDR_coverage |   FQE_coverage |      ESS |
|:-----------|-------------:|----------:|----------:|----------:|---------------:|---------------:|---------:|
| D_tau1     |       -5.686 |     0.206 |    -7.76  |    -7.594 |            0   |            0.1 | 1487.66  |
| D_tau10    |       -1.429 |     0.287 |    -2.173 |    -2.325 |            0.1 |            0   | 4783.45  |
| D_tau2     |       -4.509 |     0.207 |    -5.945 |    -5.983 |            0.2 |            0   | 2772.54  |
| D_tau3     |       -3.606 |     0.24  |    -4.903 |    -5.014 |            0.1 |            0.1 | 3664.22  |
| D_tau30    |       -0.407 |     0.292 |    -0.843 |    -0.995 |            0.2 |            0   | 4850.78  |
| D_tau5     |       -2.552 |     0.239 |    -3.615 |    -3.741 |            0.1 |            0   | 4448.63  |
| bc         |        4.156 |     0.861 |     4.184 |     2.455 |            0.9 |            0.3 |   10.385 |
| clinicians |        0     |     0     |    -1.236 |    -1.723 |            0.3 |            0   | 2316.18  |
| cql_spec   |       -8.236 |     0.248 |   -11.382 |   -13.215 |            0.6 |            0   |    5.872 |
| ddqn       |       -1.236 |     8.686 |    13.522 |    14.787 |            0.1 |            0   |    2.96  |
| ours_ABC   |       -8.205 |     0.228 |    -8.414 |   -10.679 |            0.6 |            0.1 |    4.434 |
| spibb      |       -2.225 |     0.263 |    -2.738 |    -3.348 |            0.9 |            0.1 |   27.469 |

Spearman correlation between true and estimated Δ across methods: WDR 0.63 (range 0.43–0.97), FQE 0.77.

## Certificate (Theorems 1–2): validity and power by certification-set size

|   n_cert |   certified_rate |   certified_but_worse |   mean_true_gain_deployed |   mean_bound |
|---------:|-----------------:|----------------------:|--------------------------:|-------------:|
|     1500 |                0 |                     0 |                         0 |        0.857 |
|     5000 |                0 |                     0 |                         0 |        0.267 |
|    20000 |                0 |                     0 |                         0 |        0.069 |

certified_but_worse must stay ≤ δ = 0.05 (validity); certified_rate is the power.

## Certificate power and validity (family × η × certification stays)

|                           |   datasets |   power_certified |   wrong_certified_worse |   bound_overclaims |   mean_true_gain_when_certified_pp |   guard_fired |   changed_per_stay |
|:--------------------------|-----------:|------------------:|------------------------:|-------------------:|-----------------------------------:|--------------:|-------------------:|
| ('deferral', 0.0, 1500)   |         10 |               0   |                       0 |                0   |                            nan     |           0.6 |              1.147 |
| ('deferral', 0.0, 5000)   |         10 |               0   |                       0 |                0   |                            nan     |           1   |              1.115 |
| ('deferral', 0.0, 20000)  |         10 |               0   |                       0 |                0   |                            nan     |           1   |              1.156 |
| ('deferral', 0.01, 1500)  |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.519 |
| ('deferral', 0.01, 5000)  |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.487 |
| ('deferral', 0.01, 20000) |         10 |               0.4 |                       0 |                0.1 |                             -0.18  |           0.2 |              0.784 |
| ('deferral', 0.02, 1500)  |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.105 |
| ('deferral', 0.02, 5000)  |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.018 |
| ('deferral', 0.02, 20000) |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.036 |
| ('deferral', 0.05, 1500)  |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.013 |
| ('deferral', 0.05, 5000)  |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.005 |
| ('deferral', 0.05, 20000) |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.002 |
| ('full', 0.0, 1500)       |         10 |               0   |                       0 |                0   |                            nan     |           1   |             15.012 |
| ('full', 0.0, 5000)       |         10 |               0   |                       0 |                0   |                            nan     |           1   |             15.051 |
| ('full', 0.0, 20000)      |         10 |               0   |                       0 |                0   |                            nan     |           1   |             15.064 |
| ('full', 0.01, 1500)      |         10 |               0.5 |                       0 |                0   |                             -4.794 |           0   |             11.669 |
| ('full', 0.01, 5000)      |         10 |               0.8 |                       0 |                0.1 |                             -4.819 |           0   |             13.914 |
| ('full', 0.01, 20000)     |         10 |               0.8 |                       0 |                0.1 |                             -5.754 |           0.2 |             15.064 |
| ('full', 0.02, 1500)      |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.105 |
| ('full', 0.02, 5000)      |         10 |               0.1 |                       0 |                0   |                             -5.545 |           0   |              0.405 |
| ('full', 0.02, 20000)     |         10 |               0.1 |                       0 |                0   |                             -5.63  |           0   |              0.775 |
| ('full', 0.05, 1500)      |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.013 |
| ('full', 0.05, 5000)      |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.005 |
| ('full', 0.05, 20000)     |         10 |               0   |                       0 |                0   |                            nan     |           0   |              0.002 |

power_certified: share of datasets with a certified policy. wrong_certified_worse: certified a policy that is truly worse (Theorem 1 failure; must be ≤ δ = 0.05). bound_overclaims: certified bound promises more benefit than the truth (Corollary failure). guard_fired: the A2 falsification guard blocked the candidate. Family 'deferral' = Amendment-1 thresholds; 'full' also allows light / no deferral.