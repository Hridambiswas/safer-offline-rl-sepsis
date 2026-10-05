# RL Sepsis Treatment — results

Dataset: **full** — MIMIC-IV v3.1 development (70/10/20 by patient), eICU-CRD v2.0 external validation. Values are off-policy estimates of the undiscounted outcome, converted to **estimated mortality**. **Δ** is the paired difference to the clinicians' policy π̂_b evaluated with the **same estimator** on identical bootstrap resamples, which cancels the bias the estimators share (negative = fewer deaths); 95 % CIs, mean over seeds. The difference to the observed mortality is in `evaluation/summary_<split>.csv` (dMort_*).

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
| Random                               | Naive           |                    30.52 | +3.35 [+0.47, +24.02]        | +9.43 [+9.17, +9.68]         |           0.01  | 1.1 †  |                   0.707 | 0.678 |          0.2   |      0.024 |            3.51 |       1 |
| Always max dose                      | Naive           |                    43.52 | +16.35 [+1.19, +41.57]       | +14.12 [+13.48, +14.75]      |           0.018 | 2.4 †  |                   0.965 | 0.792 |          0.992 |      0.013 |            5.57 |       1 |
| Most frequent dose                   | Naive           |                    44.66 | +17.49 [-5.38, +42.01]       | -4.43 [-4.90, -3.95]         |           0.102 | 1.0 †  |                   0.748 | 0.199 |          0.002 |      0.04  |            2.42 |       1 |
| Clinicians (observed)                | Clinicians      |                    27.57 | +0.40 [+0.06, +0.74]         | -0.44 [-0.59, -0.30]         |           0.014 | 6073.0 |                   0     | 0.033 |          0.06  |      0.027 |            1.38 |       1 |
| Behaviour cloning                    | Imitation       |                    33.56 | +6.39 [-0.13, +14.66]        | +0.55 [+0.19, +0.95]         |           0.03  | 14.9 † |                   0.518 | 0.007 |          0.057 |      0.028 |            1.03 |       1 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                    45.99 | +18.82 [-5.67, +30.48]       | +1.73 [+1.39, +2.10]         |           0.186 | 3.1 †  |                   0.883 | 0.34  |          0.041 |      0.016 |            2.53 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                    27.26 | +0.09 [-16.82, +16.12]       | +3.77 [+3.43, +4.14]         |           0.513 | 1.8 †  |                   0.919 | 0.45  |          0.06  |      0.02  |            2.75 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    19.46 | -7.71 [-21.18, +9.27]        | +0.95 [+0.61, +1.30]         |           0.726 | 1.3 †  |                   0.851 | 0.237 |          0.041 |      0.018 |            2.23 |       5 |
| Factored CQL (Tang 2022)             | Prior work      |                    25.53 | -1.64 [-20.69, +15.20]       | -0.74 [-1.07, -0.36]         |           0.48  | 2.7 †  |                   0.843 | 0.216 |          0.031 |      0.018 |            2.19 |       5 |
| Discrete BCQ (Fujimoto 2019)         | Prior work      |                    24.55 | -2.62 [-11.35, +10.30]       | -1.81 [-2.18, -1.46]         |           0.452 | 3.2 †  |                   0.623 | 0.009 |          0.045 |      0.025 |            1.25 |       5 |
| Discrete IQL (Kostrikov 2022)        | Prior work      |                    23.38 | -3.79 [-16.34, +6.59]        | -2.61 [-3.03, -2.17]         |           0.511 | 4.8 †  |                   0.582 | 0.011 |          0.053 |      0.028 |            1.23 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    22.96 | -4.21 [-12.96, +6.95]        | +0.44 [+0.14, +0.77]         |           0.632 | 11.7 † |                   0.502 | 0.072 |          0.052 |      0.026 |            1.71 |       5 |
| + GRU encoder                        | Ours (ablation) |                    31.44 | +4.27 [-18.50, +22.01]       | +0.01 [-0.33, +0.37]         |           0.486 | 1.8 †  |                   0.842 | 0.217 |          0.035 |      0.016 |            2.15 |       5 |
| + ensemble                           | Ours (ablation) |                    26.49 | -0.67 [-17.20, +20.17]       | -0.06 [-0.41, +0.33]         |           0.481 | 1.3 †  |                   0.825 | 0.139 |          0.025 |      0.015 |            2    |       5 |
| + A (shaped reward)                  | Ours (ablation) |                    25.66 | -1.51 [-22.12, +15.46]       | -1.46 [-1.83, -1.07]         |           0.604 | 1.5 †  |                   0.832 | 0.149 |          0.019 |      0.015 |            2.06 |       5 |
| + A + B (density)                    | Ours (ablation) |                    20.77 | -6.39 [-20.60, +20.85]       | -0.72 [-1.08, -0.34]         |           0.52  | 1.4 †  |                   0.834 | 0.16  |          0.019 |      0.015 |            2.08 |       5 |
| + A + B (ensemble std)               | Ours (ablation) |                    26.7  | -0.47 [-18.76, +16.33]       | -1.36 [-1.71, -0.97]         |           0.54  | 1.4 †  |                   0.834 | 0.162 |          0.022 |      0.015 |            2.08 |       5 |
| + A + B (bound-matched)              | Ours (ablation) |                    20.78 | -6.39 [-18.92, +15.69]       | -0.91 [-1.26, -0.53]         |           0.61  | 1.6 †  |                   0.841 | 0.166 |          0.024 |      0.014 |            2.13 |       5 |
| + A + B + C                          | Ours (ablation) |                    22.1  | -5.07 [-24.33, +8.55]        | -1.48 [-1.84, -1.10]         |           0.697 | 1.3 †  |                   0.84  | 0.154 |          0.016 |      0.015 |            2.02 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    24.95 | -2.22 [-22.79, +11.69]       | -0.77 [-1.13, -0.38]         |           0.622 | 1.3 †  |                   0.84  | 0.154 |          0.016 |      0.009 |            2.02 |       5 |
| Ours (final): + certified deferral D | Ours            |                    26.51 | -0.65 [-1.39, +0.03]         | -1.48 [-1.66, -1.28]         |           0.792 | 1047.4 |                   0.024 | 0.028 |          0.057 |      0.024 |            1.36 |       5 |

### TOPSIS ranking and robustness

| label                                |   TOPSIS score |   Rank (config weights) |   Rank (equal weights) |   Rank (without ESS) |   SMAA rank-1 acceptability |   SMAA mean rank |
|:-------------------------------------|---------------:|------------------------:|-----------------------:|---------------------:|----------------------------:|-----------------:|
| Clinicians (observed)                |          0.858 |                       1 |                      1 |                   10 |                       0.748 |            3.154 |
| Ours (final): + certified deferral D |          0.621 |                       2 |                      2 |                    6 |                       0.008 |            5.318 |
| Discrete BCQ (Fujimoto 2019)         |          0.579 |                       3 |                     12 |                    8 |                       0.007 |           10.446 |
| + A + B + C                          |          0.577 |                       4 |                      4 |                    1 |                       0.031 |            4.754 |
| + A + B (density)                    |          0.576 |                       5 |                      6 |                    2 |                       0.011 |            7.12  |
| + dead-end filter (blueprint full)   |          0.574 |                       6 |                      3 |                    3 |                       0.095 |            5.167 |
| + A + B (bound-matched)              |          0.574 |                       7 |                      9 |                    4 |                       0.003 |            9.03  |
| Discrete IQL (Kostrikov 2022)        |          0.573 |                       8 |                     16 |                   12 |                       0     |           14.132 |
| + A (shaped reward)                  |          0.572 |                       9 |                      5 |                    5 |                       0.003 |            6.104 |
| + ensemble                           |          0.57  |                      10 |                      7 |                    7 |                       0     |            7.901 |
| + A + B (ensemble std)               |          0.568 |                      11 |                     10 |                    9 |                       0.001 |            9.472 |
| SPIBB-DQN (Laroche 2019)             |          0.566 |                      12 |                     18 |                   13 |                       0     |           15.284 |
| Factored CQL (Tang 2022)             |          0.559 |                      13 |                      8 |                   11 |                       0.036 |            8.634 |
| Behaviour cloning                    |          0.558 |                      14 |                     13 |                   15 |                       0     |           14.412 |
| CQL α=0.1 (Kaushik 2022; spec)       |          0.555 |                      15 |                     14 |                   14 |                       0     |           13.807 |
| + GRU encoder                        |          0.541 |                      16 |                     17 |                   16 |                       0     |           14.902 |
| Most frequent dose                   |          0.521 |                      17 |                     11 |                   17 |                       0.044 |           11.862 |
| AI Clinician (Komorowski 2018)       |          0.501 |                      18 |                     15 |                   18 |                       0     |           14.882 |
| Dueling DDQN (Raghu 2017)            |          0.487 |                      19 |                     19 |                   19 |                       0     |           17.627 |
| Random                               |          0.424 |                      20 |                     20 |                   20 |                       0.012 |           16.207 |
| Always max dose                      |          0.137 |                      21 |                     21 |                   21 |                       0     |           20.782 |

## eICU-CRD external (quality-filtered)

Clinicians' observed mortality: **21.54 %** (n = 7,917)

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) WDR | ESS    |   Moved from clinicians |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|----------------:|:-------|------------------------:|------:|---------------:|-----------:|----------------:|--------:|
| Random                               | Naive           |                    33.53 | +11.38 [-10.99, +19.13]      | +11.93 [+11.73, +12.11]      |           0.24  | 1.0 †  |                   0.631 | 0.577 |          0.2   |      0.041 |            3.55 |       1 |
| Always max dose                      | Naive           |                    64.03 | +41.88 [+19.68, +65.63]      | +32.32 [+31.79, +32.83]      |           0     | 2.0 †  |                   0.966 | 0.649 |          0.992 |      0.024 |            5.32 |       1 |
| Most frequent dose                   | Naive           |                    36.4  | +14.25 [-33.36, +26.03]      | +0.28 [-0.06, +0.64]         |           0.242 | 1.1 †  |                   0.736 | 0.052 |          0.002 |      0.096 |            2.67 |       1 |
| Clinicians (observed)                | Clinicians      |                    22.65 | +0.50 [+0.18, +0.78]         | -1.04 [-1.13, -0.95]         |           0.002 | 7917.0 |                   0     | 0.037 |          0.076 |      0.048 |            2    |       1 |
| Behaviour cloning                    | Imitation       |                    38.3  | +16.15 [-10.89, +27.99]      | -2.49 [-2.77, -2.19]         |           0.128 | 4.0 †  |                   0.633 | 0.006 |          0.073 |      0.058 |            1.62 |       1 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                    23.82 | +1.66 [-22.18, +24.55]       | +1.80 [+1.50, +2.09]         |           0.442 | 1.2 †  |                   0.887 | 0.252 |          0.039 |      0.032 |            2.65 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                    19.72 | -2.43 [-17.20, +23.69]       | +6.73 [+6.45, +7.03]         |           0.417 | 1.5 †  |                   0.914 | 0.321 |          0.093 |      0.035 |            2.94 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    16.56 | -5.60 [-20.55, +19.88]       | -1.36 [-1.62, -1.11]         |           0.594 | 1.7 †  |                   0.866 | 0.167 |          0.023 |      0.032 |            2.41 |       5 |
| Factored CQL (Tang 2022)             | Prior work      |                    19.77 | -2.39 [-17.23, +15.62]       | -1.52 [-1.79, -1.27]         |           0.519 | 1.5 †  |                   0.868 | 0.154 |          0.032 |      0.039 |            2.4  |       5 |
| Discrete BCQ (Fujimoto 2019)         | Prior work      |                     8.8  | -13.36 [-31.79, +4.54]       | -0.37 [-0.67, -0.05]         |           0.887 | 3.0 †  |                   0.743 | 0.041 |          0.046 |      0.059 |            1.91 |       5 |
| Discrete IQL (Kostrikov 2022)        | Prior work      |                    14.63 | -7.52 [-25.76, +13.25]       | -0.06 [-0.40, +0.28]         |           0.628 | 2.6 †  |                   0.714 | 0.028 |          0.035 |      0.069 |            1.91 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    18.47 | -3.68 [-10.94, +5.96]        | -1.84 [-2.03, -1.63]         |           0.637 | 26.5 † |                   0.245 | 0.037 |          0.069 |      0.047 |            2.07 |       5 |
| + GRU encoder                        | Ours (ablation) |                    13.25 | -8.90 [-25.18, +14.44]       | +1.56 [+1.29, +1.83]         |           0.599 | 1.9 †  |                   0.881 | 0.203 |          0.025 |      0.026 |            2.5  |       5 |
| + ensemble                           | Ours (ablation) |                    26.54 | +4.39 [-16.36, +27.78]       | -0.65 [-0.95, -0.35]         |           0.394 | 1.4 †  |                   0.86  | 0.116 |          0.014 |      0.023 |            2.35 |       5 |
| + A (shaped reward)                  | Ours (ablation) |                    27.68 | +5.52 [-13.93, +26.24]       | -0.11 [-0.42, +0.20]         |           0.357 | 1.8 †  |                   0.86  | 0.116 |          0.014 |      0.025 |            2.39 |       5 |
| + A + B (density)                    | Ours (ablation) |                    19.15 | -3.01 [-20.38, +16.78]       | -0.71 [-1.01, -0.42]         |           0.432 | 1.1 †  |                   0.863 | 0.121 |          0.014 |      0.025 |            2.4  |       5 |
| + A + B (ensemble std)               | Ours (ablation) |                    29.95 | +7.79 [-12.96, +24.01]       | -0.63 [-0.91, -0.33]         |           0.424 | 1.6 †  |                   0.863 | 0.125 |          0.017 |      0.025 |            2.4  |       5 |
| + A + B (bound-matched)              | Ours (ablation) |                    27.56 | +5.41 [-16.45, +21.11]       | -0.60 [-0.90, -0.27]         |           0.391 | 1.4 †  |                   0.864 | 0.123 |          0.018 |      0.026 |            2.42 |       5 |
| + A + B + C                          | Ours (ablation) |                    17.13 | -5.02 [-19.91, +19.34]       | -0.14 [-0.45, +0.16]         |           0.628 | 1.6 †  |                   0.865 | 0.113 |          0.013 |      0.026 |            2.32 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    17.28 | -4.87 [-26.14, +17.77]       | +0.03 [-0.26, +0.33]         |           0.686 | 1.6 †  |                   0.865 | 0.114 |          0.014 |      0.015 |            2.33 |       5 |
| Ours (final): + certified deferral D | Ours            |                    21.54 | -0.61 [-1.09, -0.14]         | -0.87 [-1.02, -0.72]         |           0.818 | 2672.8 |                   0.025 | 0.033 |          0.072 |      0.043 |            1.99 |       5 |

### TOPSIS ranking and robustness

| label                                |   TOPSIS score |   Rank (config weights) |   Rank (equal weights) |   Rank (without ESS) |   SMAA rank-1 acceptability |   SMAA mean rank |
|:-------------------------------------|---------------:|------------------------:|-----------------------:|---------------------:|----------------------------:|-----------------:|
| Clinicians (observed)                |          0.863 |                       1 |                      1 |                    8 |                       0.751 |            3.333 |
| Ours (final): + certified deferral D |          0.706 |                       2 |                      2 |                    5 |                       0.013 |            4.127 |
| Discrete BCQ (Fujimoto 2019)         |          0.627 |                       3 |                     12 |                    6 |                       0.032 |           10.406 |
| SPIBB-DQN (Laroche 2019)             |          0.626 |                       4 |                     10 |                    3 |                       0.013 |            9.406 |
| + dead-end filter (blueprint full)   |          0.623 |                       5 |                      3 |                    1 |                       0.12  |            5.231 |
| + A + B + C                          |          0.622 |                       6 |                      4 |                    2 |                       0.012 |            5.915 |
| + A + B (density)                    |          0.62  |                       7 |                      5 |                    4 |                       0.011 |            6.019 |
| Discrete IQL (Kostrikov 2022)        |          0.616 |                       8 |                     14 |                   12 |                       0.003 |           12.42  |
| CQL α=0.1 (Kaushik 2022; spec)       |          0.615 |                       9 |                     11 |                    7 |                       0.004 |           10.094 |
| + GRU encoder                        |          0.613 |                      10 |                     13 |                    9 |                       0.017 |           11.614 |
| Factored CQL (Tang 2022)             |          0.611 |                      11 |                     15 |                   10 |                       0.001 |           12.484 |
| + ensemble                           |          0.609 |                      12 |                      6 |                   11 |                       0.021 |            6.725 |
| + A + B (bound-matched)              |          0.604 |                      13 |                      7 |                   13 |                       0     |            9.417 |
| + A (shaped reward)                  |          0.602 |                      14 |                      8 |                   14 |                       0     |           10.159 |
| + A + B (ensemble std)               |          0.598 |                      15 |                      9 |                   15 |                       0     |           10.845 |
| Dueling DDQN (Raghu 2017)            |          0.582 |                      16 |                     16 |                   16 |                       0     |           13.625 |
| Behaviour cloning                    |          0.573 |                      17 |                     19 |                   17 |                       0     |           16.939 |
| Most frequent dose                   |          0.56  |                      18 |                     17 |                   19 |                       0.002 |           15.897 |
| AI Clinician (Komorowski 2018)       |          0.558 |                      19 |                     18 |                   18 |                       0     |           16.986 |
| Random                               |          0.46  |                      20 |                     20 |                   20 |                       0     |           18.538 |
| Always max dose                      |          0.154 |                      21 |                     21 |                   21 |                       0     |           20.819 |

## eICU-CRD external (all hospitals)

Clinicians' observed mortality: **21.16 %** (n = 17,489)

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) WDR | ESS     |   Moved from clinicians |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|----------------:|:--------|------------------------:|------:|---------------:|-----------:|----------------:|--------:|
| Clinicians (observed)                | Clinicians      |                    21.44 | -0.04 [-0.17, +0.11]         | +0.22 [+0.17, +0.27]         |           0.686 | 17489.0 |                   0     | 0.035 |          0.051 |      0.033 |            1.22 |       1 |
| Behaviour cloning                    | Imitation       |                    26.42 | +4.94 [-5.11, +23.81]        | -1.28 [-1.37, -1.20]         |           0.166 | 2.8 †   |                   0.362 | 0.007 |          0.046 |      0.039 |            0.92 |       1 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                     3.95 | -17.53 [-37.10, +12.54]      | -0.65 [-0.78, -0.52]         |           0.768 | 1.5 †   |                   0.887 | 0.515 |          0.029 |      0.017 |            2.97 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                     9.73 | -11.75 [-31.40, +29.39]      | +4.10 [+3.96, +4.23]         |           0.612 | 1.4 †   |                   0.936 | 0.576 |          0.087 |      0.019 |            3.29 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    27.82 | +6.34 [-20.19, +25.41]       | -2.85 [-2.97, -2.73]         |           0.526 | 1.5 †   |                   0.859 | 0.432 |          0.016 |      0.018 |            2.63 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    13.61 | -7.87 [-14.56, +4.24]        | -2.44 [-2.54, -2.35]         |           0.875 | 6.7 †   |                   0.191 | 0.047 |          0.047 |      0.033 |            1.42 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    15.58 | -5.90 [-20.73, +14.38]       | -2.41 [-2.54, -2.28]         |           0.576 | 1.0 †   |                   0.871 | 0.422 |          0.011 |      0.008 |            2.63 |       5 |
| Ours (final): + certified deferral D | Ours            |                    21.07 | -0.41 [-1.02, +0.08]         | -2.16 [-2.25, -2.08]         |           0.663 | 7100.5  |                   0.017 | 0.033 |          0.049 |      0.03  |            1.21 |       5 |

### TOPSIS ranking and robustness

| label                                |   TOPSIS score |   Rank (config weights) |   Rank (equal weights) |   Rank (without ESS) |   SMAA rank-1 acceptability |   SMAA mean rank |
|:-------------------------------------|---------------:|------------------------:|-----------------------:|---------------------:|----------------------------:|-----------------:|
| Clinicians (observed)                |          0.642 |                       1 |                      1 |                    4 |                       0.493 |            2.792 |
| Ours (final): + certified deferral D |          0.553 |                       2 |                      2 |                    2 |                       0.054 |            3.12  |
| SPIBB-DQN (Laroche 2019)             |          0.472 |                       3 |                      4 |                    1 |                       0.064 |            4.103 |
| Behaviour cloning                    |          0.435 |                       4 |                      5 |                    5 |                       0.002 |            6.051 |
| + dead-end filter (blueprint full)   |          0.428 |                       5 |                      3 |                    3 |                       0.343 |            2.782 |
| Dueling DDQN (Raghu 2017)            |          0.38  |                       6 |                      7 |                    6 |                       0.018 |            5.508 |
| CQL α=0.1 (Kaushik 2022; spec)       |          0.377 |                       7 |                      6 |                    7 |                       0.026 |            4.866 |
| AI Clinician (Komorowski 2018)       |          0.25  |                       8 |                      8 |                    8 |                       0     |            6.776 |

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
| 30   |                   0.007 | 1023.5 | -0.25 [-0.73, +0.27]         | -0.67 [-0.85, -0.48]         | 0.032 |      0.024 |
| 10   |                   0.014 | 1031.1 | -0.31 [-0.92, +0.31]         | -1.70 [-1.89, -1.49]         | 0.03  |      0.024 |
|  5   |                   0.024 | 1031.2 | -0.38 [-0.93, +0.23]         | -0.96 [-1.15, -0.76]         | 0.028 |      0.024 |
|  3   |                   0.038 | 891.7  | -0.63 [-1.32, +0.06]         | -1.70 [-1.89, -1.50]         | 0.025 |      0.024 |
|  2   |                   0.054 | 559.9  | -0.78 [-1.58, +0.05]         | -1.58 [-1.77, -1.37]         | 0.023 |      0.023 |
|  1   |                   0.1   | 45.3   | -0.50 [-3.35, +1.23]         | -1.14 [-1.34, -0.93]         | 0.019 |      0.023 |
|  0.3 |                   0.276 | 3.5 †  | +0.72 [-10.57, +13.86]       | -2.31 [-2.54, -2.06]         | 0.02  |      0.021 |

## Contribution D — deviation–benefit frontier (eICU-CRD external (quality-filtered))

The final method with κ, δ and n_min as selected on validation, at fixed temperatures τ (smaller τ = further from the clinicians). Descriptive only: τ is selected on validation (selected per seed: 10, 10, 10, 3, 3); this table is never used for selection.

|    τ |   Moved from clinicians | ESS    | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   OOD |   Dead-end |
|-----:|------------------------:|:-------|:-----------------------------|:-----------------------------|------:|-----------:|
| 30   |                   0.007 | 4238.4 | -0.05 [-0.48, +0.41]         | -0.42 [-0.57, -0.27]         | 0.036 |      0.044 |
| 10   |                   0.014 | 3730.2 | -0.34 [-0.77, +0.11]         | -0.88 [-1.03, -0.73]         | 0.034 |      0.044 |
|  5   |                   0.026 | 2747.7 | -0.58 [-1.10, -0.08]         | -0.64 [-0.79, -0.49]         | 0.032 |      0.043 |
|  3   |                   0.04  | 1561.9 | -1.37 [-2.62, -0.39]         | -1.25 [-1.39, -1.10]         | 0.03  |      0.043 |
|  2   |                   0.058 | 737.8  | -4.91 [-8.61, -0.44]         | -1.70 [-1.85, -1.55]         | 0.028 |      0.042 |
|  1   |                   0.106 | 39.4   | -8.54 [-14.67, +0.44]        | -2.06 [-2.22, -1.91]         | 0.025 |      0.041 |
|  0.3 |                   0.265 | 2.6 †  | -17.86 [-27.98, +4.13]       | -2.81 [-2.99, -2.63]         | 0.024 |      0.039 |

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

95 % CIs resample patients within the subgroup (mean over seeds). Subgroups were not pre-specified as hypotheses: treat a single subgroup whose CI excludes 0 as hypothesis-generating (≈ 20 subgroups → about one by chance).

| subgroup              |    n |   Observed mortality % | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |
|:----------------------|-----:|-----------------------:|:-----------------------------|:-----------------------------|
| Age < 65              | 2614 |                  19.63 | -0.28 [-0.88, +0.30]         | -1.16 [-1.43, -0.88]         |
| Age ≥ 65              | 3459 |                  32.64 | -0.90 [-1.95, +0.13]         | -1.73 [-2.01, -1.43]         |
| Female                | 2573 |                  29.27 | -0.31 [-1.01, +0.42]         | -0.71 [-1.04, -0.37]         |
| Heart failure         | 1883 |                  35.26 | -0.40 [-1.49, +0.69]         | -2.38 [-2.79, -1.98]         |
| Male                  | 3500 |                  25.4  | -0.88 [-1.95, +0.13]         | -2.05 [-2.31, -1.78]         |
| No shock at onset     | 5164 |                  25.48 | -0.65 [-1.38, +0.02]         | -1.73 [-1.94, -1.51]         |
| Race: Asian           |  201 |                  28.86 | -1.38 [-3.87, +1.04]         | -1.59 [-2.75, -0.47]         |
| Race: Black           |  579 |                  27.29 | -0.42 [-1.94, +1.15]         | -2.16 [-2.85, -1.44]         |
| Race: Hispanic        |  204 |                  19.12 | -0.96 [-3.36, +1.36]         | -0.98 [-2.05, +0.05]         |
| Race: Other/Unknown   | 1110 |                  32.7  | -0.45 [-1.88, +0.96]         | -1.17 [-1.63, -0.69]         |
| Race: White           | 3979 |                  25.74 | -0.66 [-1.43, +0.14]         | -1.49 [-1.73, -1.25]         |
| Renal disease         | 1426 |                  36.4  | -2.32 [-4.06, -0.48]         | -2.89 [-3.40, -2.43]         |
| SOFA tertile 1        | 2658 |                  19.6  | -0.60 [-1.37, +0.20]         | -1.80 [-2.07, -1.52]         |
| SOFA tertile 2        | 1466 |                  27.08 | +0.03 [-0.89, +0.98]         | -1.79 [-2.21, -1.36]         |
| SOFA tertile 3        | 1949 |                  37.15 | -1.13 [-2.44, +0.25]         | -0.82 [-1.25, -0.44]         |
| Septic shock at onset |  909 |                  35.86 | -0.64 [-2.28, +0.89]         | -0.09 [-0.59, +0.43]         |

## Subgroups — eICU-CRD external (quality-filtered) (Ours, final)

95 % CIs resample patients within the subgroup (mean over seeds). Subgroups were not pre-specified as hypotheses: treat a single subgroup whose CI excludes 0 as hypothesis-generating (≈ 20 subgroups → about one by chance).

| subgroup              |    n |   Observed mortality % | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |
|:----------------------|-----:|-----------------------:|:-----------------------------|:-----------------------------|
| Age < 65              | 3388 |                  17.27 | -0.27 [-0.93, +0.35]         | -0.47 [-0.68, -0.27]         |
| Age ≥ 65              | 4529 |                  24.73 | -0.87 [-1.58, -0.24]         | -1.18 [-1.38, -0.98]         |
| Female                | 3777 |                  20.81 | -0.88 [-1.60, -0.17]         | -1.68 [-1.90, -1.46]         |
| Heart failure         |  968 |                  25.93 | -1.34 [-2.78, +0.10]         | -1.24 [-1.72, -0.73]         |
| Male                  | 4140 |                  22.2  | -0.37 [-1.04, +0.27]         | -0.14 [-0.34, +0.08]         |
| No shock at onset     | 7066 |                  18.68 | -0.52 [-1.00, -0.07]         | -0.89 [-1.04, -0.74]         |
| Race: Asian           |   80 |                  18.75 | -1.67 [-6.06, +2.72]         | -1.31 [-2.77, +0.13]         |
| Race: Black           |  754 |                  20.03 | -0.06 [-1.82, +1.44]         | -1.00 [-1.50, -0.49]         |
| Race: Hispanic        |  530 |                  25.66 | +0.00 [-1.81, +1.66]         | -1.20 [-1.81, -0.59]         |
| Race: Other/Unknown   |  541 |                  20.7  | +0.36 [-1.20, +1.82]         | -0.38 [-0.94, +0.18]         |
| Race: White           | 6012 |                  21.47 | -0.81 [-1.38, -0.26]         | -0.87 [-1.03, -0.71]         |
| Renal disease         | 1200 |                  24.92 | -0.89 [-2.39, +0.62]         | -0.65 [-1.05, -0.23]         |
| SOFA tertile 1        | 3156 |                  15.81 | -0.69 [-1.35, -0.03]         | -1.22 [-1.42, -1.03]         |
| SOFA tertile 2        | 2139 |                  19.5  | -0.14 [-1.03, +0.70]         | -0.87 [-1.15, -0.60]         |
| SOFA tertile 3        | 2622 |                  30.09 | -0.89 [-1.83, +0.04]         | -0.46 [-0.76, -0.14]         |
| Septic shock at onset |  851 |                  45.24 | -1.30 [-3.23, +0.57]         | -0.76 [-1.33, -0.19]         |

Hospitals with ≥ 30 stays: 39; Δ estimated mortality < 0 in 64% of them; CI excludes 0 in 5%.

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