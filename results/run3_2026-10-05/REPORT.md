# RL Sepsis Treatment — results

Dataset: **full** — MIMIC-IV v3.1 development (70/10/20 by patient), eICU-CRD v2.0 external validation. Values are off-policy estimates of the undiscounted outcome, converted to **estimated mortality**. **Δ** is the paired difference to the clinicians' policy π̂_b evaluated with the **same estimator** on identical bootstrap resamples, which cancels the bias the estimators share (negative = fewer deaths). Point estimates are means over 5 seeds; the 95 % CIs combine patient resampling with the spread between seeds (FQE re-fits and training randomness; Student-t, K − 1 d.f.), so they include the estimators' re-fit noise. The difference to the observed mortality is in `evaluation/summary_<split>.csv` (dMort_*).

† ESS < 30: WIS and WDR rest on very few patients and are unreliable; read the FQE column for these methods (model-based, no importance weights).

## Cohorts

| source   |   candidate stays (suspected infection) |   Sepsis-3 cohort (stays) |   patients |   4-h steps |   mean steps / stay |   mortality |   minutes |
|:---------|----------------------------------------:|--------------------------:|-----------:|------------:|--------------------:|------------:|----------:|
| mimic    |                                   42435 |                     30368 |      30368 |      346705 |                11.4 |       0.27  |      10.6 |
| eicu     |                                   25268 |                     17489 |      17489 |      196658 |                11.2 |       0.212 |       5.5 |

## MIMIC-IV test

Clinicians' observed mortality: **27.04 %** (n = 6,073)

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) WDR | ESS    |   Moved from clinicians |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|----------------:|:-------|------------------------:|------:|---------------:|-----------:|----------------:|--------:|
| Random                               | Naive           |                    41.05 | +13.84 [+2.13, +23.57]       | +10.22 [+9.08, +11.36]       |           0.015 | 1.1 †  |                   0.707 | 0.678 |          0.2   |      0.024 |            3.51 |       5 |
| Always max dose                      | Naive           |                    29.65 | +2.44 [-15.03, +34.03]       | +17.87 [+6.31, +29.44]       |           0.254 | 2.4 †  |                   0.965 | 0.792 |          0.992 |      0.013 |            5.57 |       5 |
| Most frequent dose                   | Naive           |                    31.7  | +4.49 [-13.19, +23.62]       | -1.14 [-4.95, +2.69]         |           0.303 | 1.0 †  |                   0.748 | 0.199 |          0.002 |      0.04  |            2.42 |       5 |
| Clinicians (observed)                | Clinicians      |                    27.21 | -0.00 [-0.00, -0.00]         | -0.00 [-0.00, -0.00]         |           0     | 6073.0 |                   0     | 0.033 |          0.06  |      0.027 |            1.38 |       5 |
| Behaviour cloning                    | Imitation       |                    28.92 | +1.71 [-4.33, +7.75]         | +0.55 [-1.07, +2.16]         |           0.266 | 14.9 † |                   0.518 | 0.007 |          0.057 |      0.028 |            1.03 |       5 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                    45.99 | +18.78 [-14.19, +39.85]      | +2.10 [+0.12, +4.10]         |           0.144 | 3.1 †  |                   0.883 | 0.34  |          0.041 |      0.016 |            2.53 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                    27.26 | +0.05 [-15.67, +15.49]       | +4.14 [+2.98, +5.31]         |           0.502 | 1.8 †  |                   0.919 | 0.45  |          0.06  |      0.02  |            2.75 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    19.46 | -7.75 [-24.41, +11.29]       | +1.32 [-0.36, +3.01]         |           0.801 | 1.3 †  |                   0.851 | 0.237 |          0.041 |      0.018 |            2.23 |       5 |
| Factored CQL (Tang 2022)             | Prior work      |                    25.53 | -1.68 [-15.54, +11.07]       | -0.36 [-2.15, +1.43]         |           0.594 | 2.7 †  |                   0.843 | 0.216 |          0.031 |      0.018 |            2.19 |       5 |
| Discrete BCQ (Fujimoto 2019)         | Prior work      |                    24.55 | -2.66 [-20.85, +18.68]       | -1.44 [-2.77, -0.11]         |           0.549 | 3.2 †  |                   0.623 | 0.009 |          0.045 |      0.025 |            1.25 |       5 |
| Discrete IQL (Kostrikov 2022)        | Prior work      |                    23.38 | -3.83 [-18.45, +11.07]       | -2.24 [-5.53, +1.04]         |           0.706 | 4.8 †  |                   0.582 | 0.011 |          0.053 |      0.028 |            1.23 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    22.96 | -4.25 [-17.20, +10.48]       | +0.81 [-2.63, +4.25]         |           0.71  | 11.7 † |                   0.502 | 0.072 |          0.052 |      0.026 |            1.71 |       5 |
| + GRU encoder                        | Ours (ablation) |                    31.44 | +4.23 [-22.91, +26.46]       | +0.38 [-0.95, +1.71]         |           0.425 | 1.8 †  |                   0.842 | 0.217 |          0.035 |      0.016 |            2.15 |       5 |
| + ensemble                           | Ours (ablation) |                    26.49 | -0.72 [-20.00, +20.90]       | +0.31 [-2.30, +2.95]         |           0.49  | 1.3 †  |                   0.825 | 0.139 |          0.025 |      0.015 |            2    |       5 |
| + A (shaped reward)                  | Ours (ablation) |                    25.66 | -1.55 [-19.27, +12.47]       | -1.09 [-2.96, +0.79]         |           0.674 | 1.5 †  |                   0.832 | 0.149 |          0.019 |      0.015 |            2.06 |       5 |
| + A + B (density)                    | Ours (ablation) |                    20.77 | -6.44 [-37.20, +32.62]       | -0.35 [-2.62, +1.97]         |           0.558 | 1.4 †  |                   0.834 | 0.16  |          0.019 |      0.015 |            2.08 |       5 |
| + A + B (ensemble std)               | Ours (ablation) |                    26.7  | -0.51 [-17.72, +14.92]       | -0.99 [-4.90, +2.95]         |           0.573 | 1.4 †  |                   0.834 | 0.162 |          0.022 |      0.015 |            2.08 |       5 |
| + A + B (bound-matched)              | Ours (ablation) |                    20.78 | -6.43 [-19.14, +13.65]       | -0.54 [-3.47, +2.42]         |           0.642 | 1.6 †  |                   0.841 | 0.166 |          0.024 |      0.014 |            2.13 |       5 |
| + A + B + C                          | Ours (ablation) |                    22.1  | -5.11 [-19.93, +6.16]        | -1.11 [-3.77, +1.57]         |           0.871 | 1.3 †  |                   0.84  | 0.154 |          0.016 |      0.015 |            2.02 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    24.95 | -2.26 [-24.89, +17.65]       | -0.40 [-4.12, +3.34]         |           0.656 | 1.3 †  |                   0.84  | 0.154 |          0.016 |      0.009 |            2.02 |       5 |
| Ours (final): + certified deferral D | Ours            |                    26.51 | -0.70 [-1.55, +0.17]         | -1.11 [-2.32, +0.10]         |           0.954 | 1047.4 |                   0.024 | 0.028 |          0.057 |      0.024 |            1.36 |       5 |

### TOPSIS ranking and robustness

| label                                |   TOPSIS score |   Rank (config weights) |   Rank (equal weights) |   Rank (without ESS) |   SMAA rank-1 acceptability |   SMAA mean rank |
|:-------------------------------------|---------------:|------------------------:|-----------------------:|---------------------:|----------------------------:|-----------------:|
| Clinicians (observed)                |          0.862 |                       1 |                      1 |                   10 |                       0.75  |            3.124 |
| Ours (final): + certified deferral D |          0.621 |                       2 |                      2 |                    7 |                       0.007 |            5.339 |
| Discrete BCQ (Fujimoto 2019)         |          0.58  |                       3 |                     12 |                    8 |                       0.006 |           10.437 |
| + A + B + C                          |          0.577 |                       4 |                      4 |                    1 |                       0.027 |            4.801 |
| + A + B (density)                    |          0.576 |                       5 |                      6 |                    2 |                       0.011 |            7.164 |
| + dead-end filter (blueprint full)   |          0.575 |                       6 |                      3 |                    3 |                       0.097 |            5.14  |
| + A + B (bound-matched)              |          0.574 |                       7 |                     10 |                    4 |                       0.003 |            9.097 |
| Discrete IQL (Kostrikov 2022)        |          0.574 |                       8 |                     15 |                   12 |                       0     |           14.193 |
| + A (shaped reward)                  |          0.573 |                       9 |                      5 |                    5 |                       0.003 |            6.158 |
| + ensemble                           |          0.57  |                      10 |                      7 |                    6 |                       0     |            7.859 |
| + A + B (ensemble std)               |          0.568 |                      11 |                     11 |                    9 |                       0.001 |            9.559 |
| Behaviour cloning                    |          0.567 |                      12 |                     13 |                   14 |                       0     |           13.915 |
| SPIBB-DQN (Laroche 2019)             |          0.566 |                      13 |                     18 |                   13 |                       0     |           15.393 |
| Factored CQL (Tang 2022)             |          0.559 |                      14 |                      8 |                   11 |                       0.03  |            8.683 |
| CQL α=0.1 (Kaushik 2022; spec)       |          0.555 |                      15 |                     14 |                   15 |                       0     |           13.891 |
| Most frequent dose                   |          0.542 |                      16 |                      9 |                   17 |                       0.057 |           11.185 |
| + GRU encoder                        |          0.542 |                      17 |                     17 |                   16 |                       0     |           15.037 |
| AI Clinician (Komorowski 2018)       |          0.501 |                      18 |                     16 |                   18 |                       0     |           14.95  |
| Dueling DDQN (Raghu 2017)            |          0.49  |                      19 |                     19 |                   19 |                       0     |           17.612 |
| Random                               |          0.404 |                      20 |                     20 |                   20 |                       0.006 |           16.756 |
| Always max dose                      |          0.192 |                      21 |                     21 |                   21 |                       0     |           20.708 |

## eICU-CRD external (quality-filtered)

Clinicians' observed mortality: **21.54 %** (n = 7,917)

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) WDR | ESS    |   Moved from clinicians |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|----------------:|:-------|------------------------:|------:|---------------:|-----------:|----------------:|--------:|
| Random                               | Naive           |                    21.58 | -0.68 [-13.40, +21.19]       | +12.97 [+12.09, +13.86]      |           0.454 | 1.0 †  |                   0.631 | 0.577 |          0.2   |      0.041 |            3.55 |       5 |
| Always max dose                      | Naive           |                    35.51 | +13.25 [-24.87, +66.06]      | +26.02 [+19.61, +32.42]      |           0.188 | 2.0 †  |                   0.966 | 0.649 |          0.992 |      0.024 |            5.32 |       5 |
| Most frequent dose                   | Naive           |                    18.82 | -3.44 [-34.39, +16.00]       | -1.20 [-3.84, +1.46]         |           0.699 | 1.1 †  |                   0.736 | 0.052 |          0.002 |      0.096 |            2.67 |       5 |
| Clinicians (observed)                | Clinicians      |                    22.26 | -0.00 [-0.00, -0.00]         | -0.00 [-0.00, -0.00]         |           0     | 7917.0 |                   0     | 0.037 |          0.076 |      0.048 |            2    |       5 |
| Behaviour cloning                    | Imitation       |                    35.38 | +13.12 [-9.81, +23.44]       | -0.40 [-3.53, +2.73]         |           0.123 | 4.0 †  |                   0.633 | 0.006 |          0.073 |      0.058 |            1.62 |       5 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                    23.82 | +1.56 [-26.17, +28.74]       | +1.67 [-1.55, +4.89]         |           0.451 | 1.2 †  |                   0.887 | 0.252 |          0.039 |      0.032 |            2.65 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                    19.72 | -2.54 [-16.76, +18.98]       | +6.61 [+2.84, +10.36]        |           0.455 | 1.5 †  |                   0.914 | 0.321 |          0.093 |      0.035 |            2.94 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    16.56 | -5.70 [-24.21, +16.93]       | -1.49 [-2.30, -0.69]         |           0.696 | 1.7 †  |                   0.866 | 0.167 |          0.023 |      0.032 |            2.41 |       5 |
| Factored CQL (Tang 2022)             | Prior work      |                    19.77 | -2.49 [-18.82, +15.76]       | -1.65 [-4.26, +0.95]         |           0.589 | 1.5 †  |                   0.868 | 0.154 |          0.032 |      0.039 |            2.4  |       5 |
| Discrete BCQ (Fujimoto 2019)         | Prior work      |                     8.8  | -13.46 [-27.04, +2.63]       | -0.49 [-3.40, +2.42]         |           0.95  | 3.0 †  |                   0.743 | 0.041 |          0.046 |      0.059 |            1.91 |       5 |
| Discrete IQL (Kostrikov 2022)        | Prior work      |                    14.63 | -7.63 [-25.16, +12.34]       | -0.19 [-2.64, +2.28]         |           0.78  | 2.6 †  |                   0.714 | 0.028 |          0.035 |      0.069 |            1.91 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    18.47 | -3.79 [-18.37, +13.13]       | -1.97 [-2.98, -0.95]         |           0.664 | 26.5 † |                   0.245 | 0.037 |          0.069 |      0.047 |            2.07 |       5 |
| + GRU encoder                        | Ours (ablation) |                    13.25 | -9.01 [-37.06, +26.22]       | +1.43 [-0.58, +3.44]         |           0.671 | 1.9 †  |                   0.881 | 0.203 |          0.025 |      0.026 |            2.5  |       5 |
| + ensemble                           | Ours (ablation) |                    26.54 | +4.28 [-11.75, +22.73]       | -0.78 [-4.74, +3.18]         |           0.269 | 1.4 †  |                   0.86  | 0.116 |          0.014 |      0.023 |            2.35 |       5 |
| + A (shaped reward)                  | Ours (ablation) |                    27.68 | +5.42 [-7.50, +17.09]        | -0.24 [-3.20, +2.73]         |           0.215 | 1.8 †  |                   0.86  | 0.116 |          0.014 |      0.025 |            2.39 |       5 |
| + A + B (density)                    | Ours (ablation) |                    19.15 | -3.11 [-28.48, +25.18]       | -0.84 [-3.56, +1.88]         |           0.562 | 1.1 †  |                   0.863 | 0.121 |          0.014 |      0.025 |            2.4  |       5 |
| + A + B (ensemble std)               | Ours (ablation) |                    29.95 | +7.68 [-20.81, +33.74]       | -0.76 [-3.31, +1.83]         |           0.277 | 1.6 †  |                   0.863 | 0.125 |          0.017 |      0.025 |            2.4  |       5 |
| + A + B (bound-matched)              | Ours (ablation) |                    27.56 | +5.30 [-17.40, +24.77]       | -0.72 [-3.94, +2.51]         |           0.328 | 1.4 †  |                   0.864 | 0.123 |          0.018 |      0.026 |            2.42 |       5 |
| + A + B + C                          | Ours (ablation) |                    17.13 | -5.13 [-26.37, +20.67]       | -0.27 [-2.54, +2.03]         |           0.62  | 1.6 †  |                   0.865 | 0.113 |          0.013 |      0.026 |            2.32 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    17.28 | -4.98 [-26.38, +18.23]       | -0.10 [-2.57, +2.41]         |           0.671 | 1.6 †  |                   0.865 | 0.114 |          0.014 |      0.015 |            2.33 |       5 |
| Ours (final): + certified deferral D | Ours            |                    21.54 | -0.72 [-1.66, +0.22]         | -1.00 [-1.83, -0.17]         |           0.949 | 2672.8 |                   0.025 | 0.033 |          0.072 |      0.043 |            1.99 |       5 |

### TOPSIS ranking and robustness

| label                                |   TOPSIS score |   Rank (config weights) |   Rank (equal weights) |   Rank (without ESS) |   SMAA rank-1 acceptability |   SMAA mean rank |
|:-------------------------------------|---------------:|------------------------:|-----------------------:|---------------------:|----------------------------:|-----------------:|
| Clinicians (observed)                |          0.857 |                       1 |                      1 |                    7 |                       0.753 |            3.352 |
| Ours (final): + certified deferral D |          0.681 |                       2 |                      2 |                    5 |                       0.014 |            4.182 |
| SPIBB-DQN (Laroche 2019)             |          0.593 |                       3 |                     10 |                    2 |                       0.012 |            9.772 |
| + dead-end filter (blueprint full)   |          0.591 |                       4 |                      3 |                    1 |                       0.121 |            5.248 |
| Discrete BCQ (Fujimoto 2019)         |          0.589 |                       5 |                     12 |                    6 |                       0.025 |           10.992 |
| + A + B + C                          |          0.589 |                       6 |                      4 |                    3 |                       0.012 |            6.069 |
| + A + B (density)                    |          0.588 |                       7 |                      5 |                    4 |                       0.011 |            6.066 |
| + ensemble                           |          0.581 |                       8 |                      6 |                   11 |                       0.023 |            6.37  |
| Discrete IQL (Kostrikov 2022)        |          0.581 |                       9 |                     13 |                   13 |                       0.003 |           12.83  |
| CQL α=0.1 (Kaushik 2022; spec)       |          0.579 |                      10 |                     11 |                    8 |                       0.004 |           10.677 |
| + A + B (bound-matched)              |          0.577 |                      11 |                      7 |                   12 |                       0     |            9.211 |
| Factored CQL (Tang 2022)             |          0.576 |                      12 |                     15 |                    9 |                       0.001 |           12.955 |
| + A (shaped reward)                  |          0.576 |                      13 |                      8 |                   14 |                       0     |            9.896 |
| + GRU encoder                        |          0.573 |                      14 |                     14 |                   10 |                       0.016 |           12.324 |
| + A + B (ensemble std)               |          0.573 |                      15 |                      9 |                   15 |                       0     |           10.524 |
| Most frequent dose                   |          0.566 |                      16 |                     17 |                   17 |                       0.004 |           13.285 |
| Behaviour cloning                    |          0.554 |                      17 |                     19 |                   18 |                       0     |           17.133 |
| Dueling DDQN (Raghu 2017)            |          0.547 |                      18 |                     16 |                   16 |                       0     |           13.801 |
| AI Clinician (Komorowski 2018)       |          0.513 |                      19 |                     18 |                   19 |                       0     |           17.353 |
| Random                               |          0.43  |                      20 |                     20 |                   20 |                       0     |           18.226 |
| Always max dose                      |          0.169 |                      21 |                     21 |                   21 |                       0     |           20.733 |

## eICU-CRD external (all hospitals)

Clinicians' observed mortality: **21.16 %** (n = 17,489)

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) WDR | ESS     |   Moved from clinicians |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|----------------:|:--------|------------------------:|------:|---------------:|-----------:|----------------:|--------:|
| Clinicians (observed)                | Clinicians      |                    21.66 | -0.00 [-0.00, -0.00]         | -0.00 [-0.00, -0.00]         |           0     | 17489.0 |                   0     | 0.035 |          0.051 |      0.033 |            1.22 |       5 |
| Behaviour cloning                    | Imitation       |                    22.44 | +0.79 [-12.46, +24.04]       | -1.60 [-2.85, -0.36]         |           0.36  | 2.8 †   |                   0.362 | 0.007 |          0.046 |      0.039 |            0.92 |       5 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                     3.95 | -17.71 [-48.73, +22.66]      | +1.17 [-0.49, +2.85]         |           0.801 | 1.5 †   |                   0.887 | 0.515 |          0.029 |      0.017 |            2.97 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                     9.73 | -11.92 [-44.20, +27.54]      | +5.92 [+4.47, +7.36]         |           0.72  | 1.4 †   |                   0.936 | 0.576 |          0.087 |      0.019 |            3.29 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    27.82 | +6.16 [-28.49, +35.00]       | -1.03 [-3.78, +1.72]         |           0.405 | 1.5 †   |                   0.859 | 0.432 |          0.016 |      0.018 |            2.63 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    13.61 | -8.05 [-12.21, -0.20]        | -0.62 [-1.16, -0.06]         |           0.978 | 6.7 †   |                   0.191 | 0.047 |          0.047 |      0.033 |            1.42 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    15.58 | -6.08 [-26.30, +17.31]       | -0.59 [-1.99, +0.82]         |           0.686 | 1.0 †   |                   0.871 | 0.422 |          0.011 |      0.008 |            2.63 |       5 |
| Ours (final): + certified deferral D | Ours            |                    21.07 | -0.59 [-1.72, +0.56]         | -0.34 [-1.11, +0.43]         |           0.88  | 7100.5  |                   0.017 | 0.033 |          0.049 |      0.03  |            1.21 |       5 |

### TOPSIS ranking and robustness

| label                                |   TOPSIS score |   Rank (config weights) |   Rank (equal weights) |   Rank (without ESS) |   SMAA rank-1 acceptability |   SMAA mean rank |
|:-------------------------------------|---------------:|------------------------:|-----------------------:|---------------------:|----------------------------:|-----------------:|
| Clinicians (observed)                |          0.667 |                       1 |                      1 |                    3 |                       0.527 |            2.567 |
| Ours (final): + certified deferral D |          0.553 |                       2 |                      2 |                    2 |                       0.033 |            3.205 |
| SPIBB-DQN (Laroche 2019)             |          0.471 |                       3 |                      4 |                    1 |                       0.06  |            4.229 |
| Behaviour cloning                    |          0.452 |                       4 |                      5 |                    4 |                       0.004 |            5.895 |
| + dead-end filter (blueprint full)   |          0.429 |                       5 |                      3 |                    5 |                       0.332 |            2.817 |
| CQL α=0.1 (Kaushik 2022; spec)       |          0.382 |                       6 |                      6 |                    6 |                       0.026 |            4.871 |
| Dueling DDQN (Raghu 2017)            |          0.38  |                       7 |                      7 |                    7 |                       0.017 |            5.567 |
| AI Clinician (Komorowski 2018)       |          0.247 |                       8 |                      8 |                    8 |                       0     |            6.848 |

## Contribution D — certified deferral

Share of decisions deferred to the clinician, and share of decisions whose recommended dose differs from the clinician model's most likely dose:

|   seed |   tau |   n_min |   kappa |   delta |   defer_test |   defer_eicu |   defer_eicu_all |   changed_vs_model_test |   changed_vs_model_eicu |   changed_vs_model_eicu_all |
|-------:|------:|--------:|--------:|--------:|-------------:|-------------:|-----------------:|------------------------:|------------------------:|----------------------------:|
|      0 |    10 |       2 |       1 |     0.5 |        0.251 |        0.611 |            0.612 |                   0.022 |                   0.014 |                       0.007 |
|      1 |    10 |       2 |       1 |     0.5 |        0.251 |        0.611 |            0.612 |                   0.021 |                   0.015 |                       0.007 |
|      2 |    10 |       0 |       0 |     0.9 |        0     |        0     |            0     |                   0.025 |                   0.043 |                       0.021 |
|      3 |     3 |       0 |       0 |     0.9 |        0     |        0     |            0     |                   0.072 |                   0.121 |                       0.057 |
|      4 |     3 |       2 |       1 |     0.8 |        0.25  |        0.611 |            0.611 |                   0.058 |                   0.04  |                       0.017 |

## Contribution D — deviation–benefit frontier (MIMIC-IV test)

The final method with κ, δ and n_min as selected on validation, at fixed temperatures τ (smaller τ = further from the clinicians). Descriptive only: τ is selected on validation (selected per seed: 10, 10, 10, 3, 3); this table is never used for selection.

|    τ |   Moved from clinicians | ESS    | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   OOD |   Dead-end |
|-----:|------------------------:|:-------|:-----------------------------|:-----------------------------|------:|-----------:|
| 30   |                   0.007 | 1023.5 | -0.29 [-0.52, -0.05]         | -0.30 [-1.34, +0.74]         | 0.032 |      0.024 |
| 10   |                   0.014 | 1031.1 | -0.35 [-0.95, +0.24]         | -1.33 [-2.64, -0.02]         | 0.03  |      0.024 |
|  5   |                   0.024 | 1031.2 | -0.42 [-0.96, +0.15]         | -0.59 [-1.41, +0.23]         | 0.028 |      0.024 |
|  3   |                   0.038 | 891.7  | -0.67 [-1.48, +0.15]         | -1.33 [-2.41, -0.24]         | 0.025 |      0.024 |
|  2   |                   0.054 | 559.9  | -0.82 [-1.40, -0.26]         | -1.21 [-3.01, +0.59]         | 0.023 |      0.023 |
|  1   |                   0.1   | 45.3   | -0.55 [-3.50, +1.85]         | -0.77 [-1.69, +0.16]         | 0.019 |      0.023 |
|  0.3 |                   0.276 | 3.5 †  | +0.67 [-9.22, +11.68]        | -1.93 [-3.90, +0.04]         | 0.02  |      0.021 |

## Contribution D — deviation–benefit frontier (eICU-CRD external (quality-filtered))

The final method with κ, δ and n_min as selected on validation, at fixed temperatures τ (smaller τ = further from the clinicians). Descriptive only: τ is selected on validation (selected per seed: 10, 10, 10, 3, 3); this table is never used for selection.

|    τ |   Moved from clinicians | ESS    | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   OOD |   Dead-end |
|-----:|------------------------:|:-------|:-----------------------------|:-----------------------------|------:|-----------:|
| 30   |                   0.007 | 4238.4 | -0.16 [-0.49, +0.16]         | -0.55 [-1.07, -0.03]         | 0.036 |      0.044 |
| 10   |                   0.014 | 3730.2 | -0.44 [-1.09, +0.21]         | -1.01 [-1.96, -0.05]         | 0.034 |      0.044 |
|  5   |                   0.026 | 2747.7 | -0.69 [-1.40, +0.02]         | -0.77 [-1.54, +0.00]         | 0.032 |      0.043 |
|  3   |                   0.04  | 1561.9 | -1.48 [-3.45, +0.51]         | -1.38 [-2.10, -0.65]         | 0.03  |      0.043 |
|  2   |                   0.058 | 737.8  | -5.02 [-15.37, +6.96]        | -1.83 [-2.57, -1.09]         | 0.028 |      0.042 |
|  1   |                   0.106 | 39.4   | -8.65 [-24.40, +11.83]       | -2.19 [-3.35, -1.02]         | 0.025 |      0.041 |
|  0.3 |                   0.265 | 2.6 †  | -17.97 [-49.40, +22.88]      | -2.94 [-3.97, -1.90]         | 0.024 |      0.039 |

## Contribution A — reward mechanism

Eq. 1 penalises any SOFA increase, and cardiovascular SOFA counts vasopressor use, so the original reward mechanically discourages starting vasopressors. Potential-based shaping (Eq. 5) cannot change the optimal policy:

| policy                         |   vasopressor start when MAP < 65 (no prior vasopressor) |   vasopressor use overall |
|:-------------------------------|---------------------------------------------------------:|--------------------------:|
| Clinicians                     |                                                    0.09  |                     0.243 |
| Ensemble CQL, Eq. 1 reward     |                                                    0.19  |                     0.226 |
| Ensemble CQL, Eq. 5 reward (A) |                                                    0.191 |                     0.208 |

| metric                                                             |           value |
|:-------------------------------------------------------------------|----------------:|
| trajectories                                                       | 21258           |
| |sum of intermediate terms| > 15 (outweighs outcome)               |     0.00649167  |
| survivors whose original return is negative                        |     0.000968179 |
| median |sum of intermediate terms|                                 |     3.08067     |
| mean intermediate reward when STARTING a vasopressor               |    -1.87558     |
| mean intermediate reward when NOT starting (no vasopressor before) |    -0.271059    |
| corr(original return, survival)                                    |     0.980407    |
| corr(shaped return, survival)                                      |     0.991763    |

## Subgroups — MIMIC-IV test (Ours, final)

95 % CIs resample patients within the subgroup and include the spread between seeds. Subgroups were not pre-specified as hypotheses: treat a single subgroup whose CI excludes 0 as hypothesis-generating (≈ 20 subgroups → about one by chance).

| subgroup              |    n |   Observed mortality % | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |
|:----------------------|-----:|-----------------------:|:-----------------------------|:-----------------------------|
| Age < 65              | 2614 |                  19.63 | -0.37 [-0.84, +0.10]         | -1.11 [-2.09, -0.11]         |
| Age ≥ 65              | 3459 |                  32.64 | -0.91 [-2.02, +0.30]         | -1.12 [-2.50, +0.29]         |
| Female                | 2573 |                  29.27 | -0.65 [-1.07, -0.22]         | -1.01 [-2.22, +0.20]         |
| Heart failure         | 1883 |                  35.26 | -0.48 [-1.41, +0.45]         | -1.48 [-2.95, -0.01]         |
| Male                  | 3500 |                  25.4  | -0.71 [-1.94, +0.59]         | -1.19 [-2.42, +0.04]         |
| No shock at onset     | 5164 |                  25.48 | -0.71 [-1.63, +0.25]         | -1.19 [-2.50, +0.12]         |
| Race: Asian           |  201 |                  28.86 | -0.76 [-2.37, +0.82]         | -0.88 [-2.28, +0.54]         |
| Race: Black           |  579 |                  27.29 | -0.34 [-1.39, +0.78]         | -1.49 [-2.93, -0.03]         |
| Race: Hispanic        |  204 |                  19.12 | -1.25 [-2.76, +0.25]         | -1.22 [-2.13, -0.32]         |
| Race: Other/Unknown   | 1110 |                  32.7  | -0.80 [-2.34, +0.77]         | -0.94 [-1.97, +0.09]         |
| Race: White           | 3979 |                  25.74 | -0.66 [-1.58, +0.35]         | -1.11 [-2.39, +0.17]         |
| Renal disease         | 1426 |                  36.4  | -1.44 [-3.56, +0.85]         | -1.58 [-3.04, -0.11]         |
| SOFA tertile 1        | 2658 |                  19.6  | -0.49 [-1.18, +0.20]         | -1.32 [-2.77, +0.14]         |
| SOFA tertile 2        | 1466 |                  27.08 | -0.50 [-1.26, +0.25]         | -1.20 [-2.46, +0.07]         |
| SOFA tertile 3        | 1949 |                  37.15 | -1.01 [-2.49, +0.63]         | -0.77 [-1.77, +0.24]         |
| Septic shock at onset |  909 |                  35.86 | -0.58 [-1.80, +0.58]         | -0.69 [-1.93, +0.57]         |

## Subgroups — eICU-CRD external (quality-filtered) (Ours, final)

95 % CIs resample patients within the subgroup and include the spread between seeds. Subgroups were not pre-specified as hypotheses: treat a single subgroup whose CI excludes 0 as hypothesis-generating (≈ 20 subgroups → about one by chance).

| subgroup              |    n |   Observed mortality % | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |
|:----------------------|-----:|-----------------------:|:-----------------------------|:-----------------------------|
| Age < 65              | 3388 |                  17.27 | -0.69 [-1.72, +0.31]         | -0.61 [-1.54, +0.33]         |
| Age ≥ 65              | 4529 |                  24.73 | -0.74 [-1.73, +0.24]         | -1.30 [-2.16, -0.43]         |
| Female                | 3777 |                  20.81 | -0.86 [-1.73, +0.04]         | -1.22 [-1.99, -0.44]         |
| Heart failure         |  968 |                  25.93 | -0.93 [-2.50, +0.63]         | -1.30 [-2.04, -0.54]         |
| Male                  | 4140 |                  22.2  | -0.59 [-1.64, +0.47]         | -0.81 [-1.74, +0.15]         |
| No shock at onset     | 7066 |                  18.68 | -0.71 [-1.79, +0.37]         | -1.02 [-1.87, -0.17]         |
| Race: Asian           |   80 |                  18.75 | +1.09 [-0.90, +3.13]         | -1.05 [-1.85, -0.30]         |
| Race: Black           |  754 |                  20.03 | -0.64 [-2.25, +0.95]         | -1.01 [-1.92, -0.09]         |
| Race: Hispanic        |  530 |                  25.66 | -0.13 [-1.61, +1.31]         | -1.21 [-2.04, -0.36]         |
| Race: Other/Unknown   |  541 |                  20.7  | -0.56 [-1.87, +0.79]         | -0.69 [-1.59, +0.24]         |
| Race: White           | 6012 |                  21.47 | -0.82 [-1.72, +0.11]         | -1.01 [-1.85, -0.16]         |
| Renal disease         | 1200 |                  24.92 | -1.12 [-2.69, +0.44]         | -1.40 [-2.20, -0.60]         |
| SOFA tertile 1        | 3156 |                  15.81 | -0.59 [-1.72, +0.55]         | -1.10 [-2.15, -0.04]         |
| SOFA tertile 2        | 2139 |                  19.5  | -0.64 [-1.40, +0.14]         | -1.00 [-1.80, -0.19]         |
| SOFA tertile 3        | 2622 |                  30.09 | -0.93 [-1.92, +0.08]         | -0.88 [-1.61, -0.15]         |
| Septic shock at onset |  851 |                  45.24 | -0.68 [-1.68, +0.35]         | -0.82 [-1.68, +0.03]         |

Hospitals with ≥ 30 stays: 39; Δ estimated mortality < 0 in 87% of them; CI excludes 0 in 3%.

## Concordance analysis (OVISS-style)
Adjusted OR of death for 4-h steps in which the clinician's dose matched the policy (IPTW, doubly robust, cluster-robust; median over seeds). OR < 1 means matching the policy was associated with lower mortality.

|                                                  |    OR |   OR_lo |   OR_hi |   E_value |   concordant_share |
|:-------------------------------------------------|------:|--------:|--------:|----------:|-------------------:|
| ('eicu', '+ dead-end filter (blueprint full)')   | 0.919 |   0.838 |   1.007 |     1.256 |              0.13  |
| ('eicu', 'AI Clinician (Komorowski 2018)')       | 0.929 |   0.841 |   1.027 |     1.234 |              0.077 |
| ('eicu', 'Behaviour cloning')                    | 1.078 |   1.005 |   1.157 |     1.238 |              0.362 |
| ('eicu', 'CQL α=0.1 (Kaushik 2022; spec)')       | 0.857 |   0.781 |   0.94  |     1.375 |              0.127 |
| ('eicu', 'Discrete BCQ (Fujimoto 2019)')         | 1.061 |   0.98  |   1.149 |     1.206 |              0.261 |
| ('eicu', 'Discrete IQL (Kostrikov 2022)')        | 1.085 |   0.995 |   1.184 |     1.251 |              0.289 |
| ('eicu', 'Dueling DDQN (Raghu 2017)')            | 0.834 |   0.752 |   0.924 |     1.418 |              0.107 |
| ('eicu', 'Factored CQL (Tang 2022)')             | 0.925 |   0.841 |   1.018 |     1.242 |              0.119 |
| ('eicu', 'Ours (final): + certified deferral D') | 1.075 |   1.002 |   1.154 |     1.233 |              0.36  |
| ('eicu', 'SPIBB-DQN (Laroche 2019)')             | 1.09  |   1.016 |   1.169 |     1.258 |              0.282 |
| ('test', '+ dead-end filter (blueprint full)')   | 0.813 |   0.744 |   0.89  |     1.456 |              0.152 |
| ('test', 'AI Clinician (Komorowski 2018)')       | 0.942 |   0.839 |   1.056 |     1.208 |              0.069 |
| ('test', 'Behaviour cloning')                    | 1.116 |   1.036 |   1.203 |     1.301 |              0.481 |
| ('test', 'CQL α=0.1 (Kaushik 2022; spec)')       | 0.78  |   0.713 |   0.854 |     1.519 |              0.137 |
| ('test', 'Discrete BCQ (Fujimoto 2019)')         | 1.161 |   1.07  |   1.258 |     1.366 |              0.381 |
| ('test', 'Discrete IQL (Kostrikov 2022)')        | 1.116 |   1.023 |   1.214 |     1.301 |              0.421 |
| ('test', 'Dueling DDQN (Raghu 2017)')            | 0.711 |   0.643 |   0.787 |     1.656 |              0.108 |
| ('test', 'Factored CQL (Tang 2022)')             | 0.833 |   0.761 |   0.911 |     1.42  |              0.142 |
| ('test', 'Ours (final): + certified deferral D') | 1.11  |   1.03  |   1.196 |     1.291 |              0.478 |
| ('test', 'SPIBB-DQN (Laroche 2019)')             | 1.229 |   1.133 |   1.334 |     1.456 |              0.289 |

Falsification (shuffled recommendations, expected OR ≈ 1): ai_clinician (eicu) 0.95, bc (eicu) 1.07, bcq (eicu) 1.05, cql_spec (eicu) 0.93, ddqn (eicu) 0.95, factored_cql (eicu) 0.95, iql (eicu) 1.04, ours_ABC_DE (eicu) 0.92, ours_full (eicu) 1.06, spibb (eicu) 0.99, ai_clinician (test) 1.01, bc (test) 1.14, bcq (test) 1.11, cql_spec (test) 0.98, ddqn (test) 0.94, factored_cql (test) 0.98, iql (test) 1.10, ours_ABC_DE (test) 0.93, ours_full (test) 1.12, spibb (test) 1.02

## Guideline-anchored counterfactual audits

Pass rate (no guideline-contradicting change):

| label                                |   P1 worsening shock |   P2 rising lactate |   P3 fluid overload |   P4 haemodynamic recovery |   mean pass rate |
|:-------------------------------------|---------------------:|--------------------:|--------------------:|---------------------------:|-----------------:|
| Discrete IQL (Kostrikov 2022)        |                0.976 |               0.964 |               0.619 |                      0.999 |            0.89  |
| CQL α=0.1 (Kaushik 2022; spec)       |                0.865 |               0.859 |               0.845 |                      0.96  |            0.882 |
| + dead-end filter (blueprint full)   |                0.879 |               0.858 |               0.8   |                      0.969 |            0.876 |
| Factored CQL (Tang 2022)             |                0.842 |               0.819 |               0.861 |                      0.971 |            0.873 |
| Dueling DDQN (Raghu 2017)            |                0.848 |               0.833 |               0.87  |                      0.917 |            0.867 |
| Clinician model (π̂_b)                |                0.942 |               0.944 |               0.588 |                      0.992 |            0.867 |
| Ours (final): + certified deferral D |                0.94  |               0.941 |               0.589 |                      0.992 |            0.866 |
| AI Clinician (Komorowski 2018)       |                0.816 |               0.901 |               0.834 |                      0.882 |            0.858 |
| Discrete BCQ (Fujimoto 2019)         |                0.928 |               0.926 |               0.557 |                      0.979 |            0.848 |
| SPIBB-DQN (Laroche 2019)             |                0.832 |               0.836 |               0.681 |                      0.978 |            0.832 |

Appropriate-response rate:

| label                                |   P1 worsening shock |   P2 rising lactate |   P3 fluid overload |   P4 haemodynamic recovery |
|:-------------------------------------|---------------------:|--------------------:|--------------------:|---------------------------:|
| + dead-end filter (blueprint full)   |                0.26  |               0.155 |               0.202 |                      0.157 |
| AI Clinician (Komorowski 2018)       |                0.263 |               0.12  |               0.202 |                      0.274 |
| CQL α=0.1 (Kaushik 2022; spec)       |                0.388 |               0.254 |               0.303 |                      0.244 |
| Clinician model (π̂_b)                |                0.231 |               0.149 |               0.016 |                      0.134 |
| Discrete BCQ (Fujimoto 2019)         |                0.225 |               0.189 |               0.048 |                      0.113 |
| Discrete IQL (Kostrikov 2022)        |                0.149 |               0.126 |               0.004 |                      0.07  |
| Dueling DDQN (Raghu 2017)            |                0.294 |               0.199 |               0.269 |                      0.23  |
| Factored CQL (Tang 2022)             |                0.376 |               0.282 |               0.288 |                      0.274 |
| Ours (final): + certified deferral D |                0.236 |               0.154 |               0.019 |                      0.134 |
| SPIBB-DQN (Laroche 2019)             |                0.234 |               0.171 |               0.17  |                      0.149 |

## Notes

- Off-policy estimates are not proof of clinical benefit (blueprint Sect. 14).
- A method is 'better' only if confidence intervals separate and safety is not worse.
- Prior-work methods are re-implemented and trained on the identical cohort, features, actions and splits; numbers are not copied from the original papers.
- All hyperparameters and checkpoints were selected on the validation split; the test and eICU sets were evaluated once.