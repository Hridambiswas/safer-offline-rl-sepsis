# Inverting the A2 guard: how wrong is each fold's clinician model? (diagnostic)

η_L: smallest η at which the pre-registered guard of Amendment 2 (its selected candidate and truncation, half B) no longer rejects A2(η) — a 95 % lower confidence bound on the clinician model's per-decision error. A certificate is meaningful only if its robustness value η* exceeds η_L of its fold.

## η_L per fold and seed

|        |   eta_L_prereg |
|:-------|---------------:|
| (1, 0) |         0.0725 |
| (1, 1) |         0.075  |
| (1, 2) |         0.0725 |
| (1, 3) |         0.07   |
| (1, 4) |         0.0775 |
| (2, 0) |         0.0775 |
| (2, 1) |         0.08   |
| (2, 2) |         0.075  |
| (2, 3) |         0.0775 |
| (2, 4) |         0.075  |

## Every certificate vs η_L

|   fold |   seed |   amendment |   eta | selected                                      |   changed_per_stay |   c |   bound_pp |   eta_star |   fold_eta_L | certificate_survives   |   eta_L_local | survives_local   |
|-------:|-------:|------------:|------:|:----------------------------------------------|-------------------:|----:|-----------:|-----------:|-------------:|:-----------------------|--------------:|:-----------------|
|      1 |      0 |           3 |  0.01 | tau=2|n_min=0|margin=0.0000|kappa=0|delta=0.8 |            11.3779 |   3 |    -2.7673 |     0.0141 |        0.07  | False                  |        0.0275 | False            |
|      1 |      0 |           3 |  0.02 | tau=1|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3272 |   5 |    -3.4709 |     0.026  |        0.07  | False                  |        0.07   | False            |
|      1 |      1 |           3 |  0.01 | tau=3|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3291 |  10 |    -2.8586 |     0.0136 |        0.07  | False                  |        0.015  | False            |
|      1 |      1 |           3 |  0.02 | tau=2|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3291 |  10 |    -2.2269 |     0.023  |        0.07  | False                  |        0.03   | False            |
|      1 |      2 |           3 |  0.01 | tau=2|n_min=0|margin=0.0000|kappa=1|delta=0.8 |            11.3774 |   3 |    -1.5536 |     0.0123 |        0.07  | False                  |        0.025  | False            |
|      1 |      2 |           3 |  0.05 | tau=1|n_min=0|margin=0.8429|kappa=0|delta=0.5 |             2.5745 |  10 |    -0.6266 |     0.0551 |        0.07  | False                  |        0.1    | False            |
|      1 |      3 |           3 |  0.01 | tau=3|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3239 |  10 |    -2.4265 |     0.0131 |        0.07  | False                  |        0.015  | False            |
|      1 |      3 |           3 |  0.02 | tau=1|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3239 |   5 |    -3.6214 |     0.0264 |        0.07  | False                  |        0.0675 | False            |
|      1 |      4 |           3 |  0.01 | tau=1|n_min=0|margin=0.0000|kappa=1|delta=0.5 |            11.3309 |   5 |    -4.3385 |     0.0175 |        0.07  | False                  |        0.0675 | False            |
|      1 |      4 |           3 |  0.02 | tau=1|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3249 |   5 |    -3.4618 |     0.026  |        0.07  | False                  |        0.0725 | False            |
|      2 |      1 |           3 |  0.01 | tau=1|n_min=0|margin=0.0000|kappa=1|delta=0.5 |            11.3418 |   5 |    -3.4361 |     0.0163 |        0.075 | False                  |        0.075  | False            |
|      2 |      2 |           3 |  0.01 | tau=1|n_min=0|margin=0.0000|kappa=1|delta=0.5 |            11.3483 |   5 |    -4.4759 |     0.0179 |        0.075 | False                  |        0.07   | False            |
|      2 |      2 |           3 |  0.02 | tau=1|n_min=0|margin=1.5410|kappa=1|delta=0.5 |             0.5296 |  50 |    -0.8577 |     0.0474 |        0.075 | False                  |        0.0025 | True             |
|      2 |      2 |           3 |  0.05 | tau=1|n_min=0|margin=0.0000|kappa=1|delta=0.5 |            11.3483 |  20 |    -0.5105 |     0.0508 |        0.075 | False                  |        0.07   | False            |
|      2 |      3 |           3 |  0.01 | tau=1|n_min=0|margin=0.0000|kappa=1|delta=0.5 |            11.3446 |   5 |    -4.3924 |     0.0179 |        0.075 | False                  |        0.0675 | False            |
|      2 |      3 |           3 |  0.02 | tau=2|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3393 |  10 |    -1.7604 |     0.0223 |        0.075 | False                  |        0.0275 | False            |
|      2 |      4 |           3 |  0.02 | tau=1|n_min=0|margin=0.0000|kappa=0|delta=0.5 |            11.3359 |   5 |    -1.7475 |     0.0231 |        0.075 | False                  |        0.07   | False            |
|      2 |      4 |           3 |  0.05 | tau=1|n_min=0|margin=0.8771|kappa=0|delta=0.5 |             2.7074 |  20 |    -0.3552 |     0.0523 |        0.075 | False                  |        0.065  | False            |

Certificates issued: 18; surviving the global η_L check: 0; surviving the local check (post hoc: η* above the candidate's own inverted guard): 1.