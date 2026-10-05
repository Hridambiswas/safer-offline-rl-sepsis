# RL Sepsis Treatment — results

Dataset: **full** — MIMIC-IV v3.1 development (70/10/20 by patient), eICU-CRD v2.0 external validation. Values are off-policy estimates of the undiscounted outcome, converted to **estimated mortality**; Δ is the paired difference to the clinicians' observed mortality on identical bootstrap resamples (negative = fewer deaths), 95 % CIs, mean over seeds.

## Cohorts

| source   |   candidate stays (suspected infection) |   Sepsis-3 cohort (stays) |   patients |   4-h steps |   mean steps / stay |   mortality |   minutes |
|:---------|----------------------------------------:|--------------------------:|-----------:|------------:|--------------------:|------------:|----------:|
| mimic    |                                   42435 |                     30368 |      30368 |      346705 |                11.4 |       0.27  |      10.6 |
| eicu     |                                   25268 |                     17489 |      17489 |      196658 |                11.2 |       0.212 |       5.5 |

## MIMIC-IV test

Clinicians' observed mortality: **27.04 %** (n = 6,073)

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) |    ESS |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|------------:|-------:|------:|---------------:|-----------:|----------------:|--------:|
| Random                               | Naive           |                    30.52 | +3.48 [+0.49, +23.93]        | +10.26 [+9.38, +11.22]       |       0.008 |    1.1 | 0.678 |          0.2   |      0.024 |            3.51 |       1 |
| Always max dose                      | Naive           |                    43.52 | +16.48 [+1.19, +41.56]       | +14.95 [+13.85, +16.11]      |       0.018 |    2.4 | 0.792 |          0.992 |      0.013 |            5.57 |       1 |
| Most frequent dose                   | Naive           |                    44.66 | +17.62 [-5.00, +42.24]       | -3.59 [-4.46, -2.64]         |       0.1   |    1   | 0.199 |          0.002 |      0.04  |            2.42 |       1 |
| Clinicians (observed)                | Clinicians      |                    27.57 | +0.53 [-0.24, +1.30]         | +0.39 [-0.44, +1.26]         |       0.084 | 6073   | 0.033 |          0.06  |      0.027 |            1.38 |       1 |
| Behaviour cloning                    | Imitation       |                    33.56 | +6.52 [-0.16, +15.06]        | +1.38 [+0.54, +2.32]         |       0.03  |   14.9 | 0.007 |          0.057 |      0.028 |            1.03 |       1 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                    45.99 | +18.95 [-5.44, +30.54]       | +2.56 [+1.66, +3.48]         |       0.181 |    3.1 | 0.34  |          0.041 |      0.016 |            2.53 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                    27.26 | +0.22 [-16.77, +16.30]       | +4.60 [+3.67, +5.56]         |       0.512 |    1.8 | 0.45  |          0.06  |      0.02  |            2.75 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    19.46 | -7.58 [-20.98, +9.38]        | +1.78 [+0.86, +2.73]         |       0.723 |    1.3 | 0.237 |          0.041 |      0.018 |            2.23 |       5 |
| Factored CQL (Tang 2022)             | Prior work      |                    25.53 | -1.51 [-20.67, +15.24]       | +0.10 [-0.83, +1.04]         |       0.476 |    2.7 | 0.216 |          0.031 |      0.018 |            2.19 |       5 |
| Discrete BCQ (Fujimoto 2019)         | Prior work      |                    24.55 | -2.49 [-11.22, +10.40]       | -0.98 [-1.86, -0.09]         |       0.446 |    3.2 | 0.009 |          0.045 |      0.025 |            1.25 |       5 |
| Discrete IQL (Kostrikov 2022)        | Prior work      |                    23.38 | -3.66 [-16.37, +6.73]        | -1.78 [-2.66, -0.86]         |       0.506 |    4.8 | 0.011 |          0.053 |      0.028 |            1.23 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    22.96 | -4.08 [-12.87, +7.03]        | +1.27 [+0.37, +2.17]         |       0.626 |   11.7 | 0.072 |          0.052 |      0.026 |            1.71 |       5 |
| + GRU encoder                        | Ours (ablation) |                    31.44 | +4.40 [-18.33, +22.25]       | +0.84 [-0.10, +1.78]         |       0.486 |    1.8 | 0.217 |          0.035 |      0.016 |            2.15 |       5 |
| + ensemble                           | Ours (ablation) |                    26.49 | -0.54 [-17.07, +20.25]       | +0.77 [-0.17, +1.73]         |       0.477 |    1.3 | 0.139 |          0.025 |      0.015 |            2    |       5 |
| + A (shaped reward)                  | Ours (ablation) |                    25.66 | -1.38 [-22.13, +15.58]       | -0.63 [-1.58, +0.33]         |       0.6   |    1.5 | 0.149 |          0.019 |      0.015 |            2.06 |       5 |
| + A + B (density)                    | Ours (ablation) |                    20.77 | -6.26 [-20.46, +21.09]       | +0.11 [-0.82, +1.06]         |       0.52  |    1.4 | 0.16  |          0.019 |      0.015 |            2.08 |       5 |
| + A + B (ensemble std)               | Ours (ablation) |                    26.7  | -0.34 [-18.78, +16.66]       | -0.53 [-1.44, +0.42]         |       0.534 |    1.4 | 0.162 |          0.022 |      0.015 |            2.08 |       5 |
| + A + B (bound-matched)              | Ours (ablation) |                    20.78 | -6.26 [-18.93, +15.72]       | -0.08 [-1.04, +0.87]         |       0.606 |    1.6 | 0.166 |          0.024 |      0.014 |            2.13 |       5 |
| + A + B + C                          | Ours (ablation) |                    22.1  | -4.94 [-24.04, +8.69]        | -0.65 [-1.59, +0.31]         |       0.694 |    1.3 | 0.154 |          0.016 |      0.015 |            2.02 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    24.95 | -2.08 [-22.62, +11.95]       | +0.06 [-0.88, +1.02]         |       0.62  |    1.3 | 0.154 |          0.016 |      0.009 |            2.02 |       5 |
| Ours (final): + certified deferral D | Ours            |                    26.51 | -0.52 [-1.53, +0.44]         | -0.65 [-1.50, +0.20]         |       0.726 | 1047.4 | 0.028 |          0.057 |      0.024 |            1.36 |       5 |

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

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) |    ESS |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|------------:|-------:|------:|---------------:|-----------:|----------------:|--------:|
| Random                               | Naive           |                    33.53 | +12.00 [-10.43, +19.93]      | +13.67 [+12.86, +14.47]      |       0.234 |  nan   | 0.577 |          0.2   |      0.041 |            3.55 |       1 |
| Always max dose                      | Naive           |                    64.03 | +42.49 [+20.13, +65.78]      | +34.06 [+33.16, +34.99]      |       0     |    2   | 0.649 |          0.992 |      0.024 |            5.32 |       1 |
| Most frequent dose                   | Naive           |                    36.4  | +14.86 [-32.40, +26.60]      | +2.02 [+1.22, +2.80]         |       0.226 |    1.1 | 0.052 |          0.002 |      0.096 |            2.67 |       1 |
| Clinicians (observed)                | Clinicians      |                    22.65 | +1.11 [+0.48, +1.75]         | +0.71 [-0.09, +1.49]         |       0     | 7917   | 0.037 |          0.076 |      0.048 |            2    |       1 |
| Behaviour cloning                    | Imitation       |                    38.3  | +16.77 [-10.20, +28.79]      | -0.74 [-1.50, +0.05]         |       0.116 |    4   | 0.006 |          0.073 |      0.058 |            1.62 |       1 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                    23.82 | +2.28 [-21.68, +25.20]       | +3.55 [+2.69, +4.38]         |       0.425 |    1.2 | 0.252 |          0.039 |      0.032 |            2.65 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                    19.72 | -1.82 [-16.72, +24.23]       | +8.48 [+7.62, +9.33]         |       0.398 |    1.5 | 0.321 |          0.093 |      0.035 |            2.94 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    16.56 | -4.98 [-19.98, +20.57]       | +0.38 [-0.42, +1.17]         |       0.582 |    1.7 | 0.167 |          0.023 |      0.032 |            2.41 |       5 |
| Factored CQL (Tang 2022)             | Prior work      |                    19.77 | -1.77 [-16.58, +16.24]       | +0.22 [-0.59, +1.03]         |       0.502 |    1.5 | 0.154 |          0.032 |      0.039 |            2.4  |       5 |
| Discrete BCQ (Fujimoto 2019)         | Prior work      |                     8.8  | -12.74 [-31.10, +5.29]       | +1.38 [+0.55, +2.18]         |       0.872 |    3   | 0.041 |          0.046 |      0.059 |            1.91 |       5 |
| Discrete IQL (Kostrikov 2022)        | Prior work      |                    14.63 | -6.90 [-25.00, +13.84]       | +1.68 [+0.89, +2.49]         |       0.621 |    2.6 | 0.028 |          0.035 |      0.069 |            1.91 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    18.47 | -3.06 [-10.37, +6.67]        | -0.09 [-0.89, +0.71]         |       0.596 |   26.5 | 0.037 |          0.069 |      0.047 |            2.07 |       5 |
| + GRU encoder                        | Ours (ablation) |                    13.25 | -8.29 [-24.53, +14.92]       | +3.30 [+2.50, +4.13]         |       0.576 |    1.9 | 0.203 |          0.025 |      0.026 |            2.5  |       5 |
| + ensemble                           | Ours (ablation) |                    26.54 | +5.01 [-15.74, +28.35]       | +1.10 [+0.27, +1.90]         |       0.372 |    1.4 | 0.116 |          0.014 |      0.023 |            2.35 |       5 |
| + A (shaped reward)                  | Ours (ablation) |                    27.68 | +6.14 [-13.30, +26.81]       | +1.63 [+0.83, +2.45]         |       0.338 |    1.8 | 0.116 |          0.014 |      0.025 |            2.39 |       5 |
| + A + B (density)                    | Ours (ablation) |                    19.15 | -2.39 [-19.69, +17.37]       | +1.03 [+0.22, +1.85]         |       0.421 |    1.1 | 0.121 |          0.014 |      0.025 |            2.4  |       5 |
| + A + B (ensemble std)               | Ours (ablation) |                    29.95 | +8.41 [-12.29, +24.67]       | +1.11 [+0.30, +1.93]         |       0.41  |    1.6 | 0.125 |          0.017 |      0.025 |            2.4  |       5 |
| + A + B (bound-matched)              | Ours (ablation) |                    27.56 | +6.02 [-15.95, +21.62]       | +1.15 [+0.31, +1.98]         |       0.373 |    1.4 | 0.123 |          0.018 |      0.026 |            2.42 |       5 |
| + A + B + C                          | Ours (ablation) |                    17.13 | -4.40 [-19.46, +20.00]       | +1.60 [+0.78, +2.43]         |       0.608 |    1.6 | 0.113 |          0.013 |      0.026 |            2.32 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    17.28 | -4.26 [-25.51, +18.46]       | +1.78 [+0.94, +2.58]         |       0.673 |    1.6 | 0.114 |          0.014 |      0.015 |            2.33 |       5 |
| Ours (final): + certified deferral D | Ours            |                    21.54 | +0.00 [-0.68, +0.71]         | +0.87 [+0.06, +1.66]         |       0.462 | 2672.8 | 0.033 |          0.072 |      0.043 |            1.99 |       5 |

### TOPSIS ranking and robustness

| label                                |   TOPSIS score |   Rank (config weights) |   Rank (equal weights) |   Rank (without ESS) |   SMAA rank-1 acceptability |   SMAA mean rank |
|:-------------------------------------|---------------:|------------------------:|-----------------------:|---------------------:|----------------------------:|-----------------:|
| Clinicians (observed)                |          0.863 |                       1 |                      1 |                    8 |                       0.751 |            3.338 |
| Ours (final): + certified deferral D |          0.707 |                       2 |                      2 |                    5 |                       0.013 |            4.132 |
| Discrete BCQ (Fujimoto 2019)         |          0.627 |                       3 |                     12 |                    6 |                       0.032 |           10.447 |
| SPIBB-DQN (Laroche 2019)             |          0.626 |                       4 |                     10 |                    3 |                       0.013 |            9.446 |
| + dead-end filter (blueprint full)   |          0.624 |                       5 |                      3 |                    1 |                       0.12  |            5.254 |
| + A + B + C                          |          0.623 |                       6 |                      4 |                    2 |                       0.012 |            5.943 |
| + A + B (density)                    |          0.62  |                       7 |                      5 |                    4 |                       0.011 |            6.045 |
| Discrete IQL (Kostrikov 2022)        |          0.616 |                       8 |                     14 |                   12 |                       0.003 |           12.462 |
| CQL α=0.1 (Kaushik 2022; spec)       |          0.616 |                       9 |                     11 |                    7 |                       0.004 |           10.125 |
| + GRU encoder                        |          0.614 |                      10 |                     13 |                    9 |                       0.017 |           11.642 |
| Factored CQL (Tang 2022)             |          0.611 |                      11 |                     15 |                   10 |                       0.001 |           12.52  |
| + ensemble                           |          0.609 |                      12 |                      6 |                   11 |                       0.021 |            6.752 |
| + A + B (bound-matched)              |          0.604 |                      13 |                      7 |                   13 |                       0     |            9.448 |
| + A (shaped reward)                  |          0.603 |                      14 |                      8 |                   14 |                       0     |           10.192 |
| + A + B (ensemble std)               |          0.599 |                      15 |                      9 |                   15 |                       0     |           10.882 |
| Dueling DDQN (Raghu 2017)            |          0.583 |                      16 |                     16 |                   16 |                       0     |           13.665 |
| Behaviour cloning                    |          0.573 |                      17 |                     19 |                   17 |                       0     |           16.982 |
| Most frequent dose                   |          0.56  |                      18 |                     17 |                   19 |                       0.002 |           15.947 |
| AI Clinician (Komorowski 2018)       |          0.559 |                      19 |                     18 |                   18 |                       0     |           17.043 |
| Random                               |          0.469 |                      20 |                     20 |                   20 |                       0     |           17.91  |
| Always max dose                      |          0.154 |                      21 |                     21 |                   21 |                       0     |           20.824 |

## eICU-CRD external (all hospitals)

Clinicians' observed mortality: **21.16 %** (n = 17,489)

| label                                | Group           |   Est. mortality % (WDR) | Δ mortality % WDR [95% CI]   | Δ mortality % FQE [95% CI]   |   P(better) |     ESS |   OOD |   Extreme dose |   Dead-end |   Dose distance |   Seeds |
|:-------------------------------------|:----------------|-------------------------:|:-----------------------------|:-----------------------------|------------:|--------:|------:|---------------:|-----------:|----------------:|--------:|
| Clinicians (observed)                | Clinicians      |                    21.44 | +0.29 [+0.02, +0.56]         | +1.30 [+0.75, +1.87]         |       0.012 | 17489   | 0.035 |          0.051 |      0.033 |            1.22 |       1 |
| Behaviour cloning                    | Imitation       |                    26.42 | +5.26 [-4.81, +24.09]        | -0.21 [-0.77, +0.36]         |       0.156 |     2.8 | 0.007 |          0.046 |      0.039 |            0.92 |       1 |
| Dueling DDQN (Raghu 2017)            | Prior work      |                     3.95 | -17.21 [-36.75, +12.80]      | +0.42 [-0.13, +1.01]         |       0.764 |     1.5 | 0.515 |          0.029 |      0.017 |            2.97 |       5 |
| AI Clinician (Komorowski 2018)       | Prior work      |                     9.73 | -11.42 [-31.10, +29.69]      | +5.17 [+4.60, +5.76]         |       0.605 |     1.4 | 0.576 |          0.087 |      0.019 |            3.29 |       5 |
| CQL α=0.1 (Kaushik 2022; spec)       | Prior work      |                    27.82 | +6.66 [-19.83, +25.67]       | -1.78 [-2.35, -1.21]         |       0.518 |     1.5 | 0.432 |          0.016 |      0.018 |            2.63 |       5 |
| SPIBB-DQN (Laroche 2019)             | Prior work      |                    13.61 | -7.55 [-14.23, +4.54]        | -1.37 [-1.91, -0.81]         |       0.863 |     6.7 | 0.047 |          0.047 |      0.033 |            1.42 |       5 |
| + dead-end filter (blueprint full)   | Ours (ablation) |                    15.58 | -5.58 [-20.45, +14.69]       | -1.34 [-1.92, -0.75]         |       0.566 |     1   | 0.422 |          0.011 |      0.008 |            2.63 |       5 |
| Ours (final): + certified deferral D | Ours            |                    21.07 | -0.09 [-0.69, +0.44]         | -1.09 [-1.63, -0.53]         |       0.386 |  7100.5 | 0.033 |          0.049 |      0.03  |            1.21 |       5 |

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

Share of decisions deferred to the clinician and share of decisions changed (recommended dose ≠ clinician's dose):

|   seed |   tau |   n_min |   kappa |   delta |   defer_test |   defer_eicu |   defer_eicu_all |   changed_test |   changed_eicu |   changed_eicu_all |
|-------:|------:|--------:|--------:|--------:|-------------:|-------------:|-----------------:|---------------:|---------------:|-------------------:|
|      0 |    10 |       2 |       1 |     0.5 |        0.251 |        0.611 |            0.612 |          0.522 |          0.639 |              0.364 |
|      1 |    10 |       2 |       1 |     0.5 |        0.251 |        0.611 |            0.612 |          0.522 |          0.639 |              0.364 |
|      2 |    10 |       0 |       0 |     0.9 |        0     |        0     |            0     |          0.521 |          0.64  |              0.365 |
|      3 |     3 |       0 |       0 |     0.9 |        0     |        0     |            0     |          0.524 |          0.644 |              0.366 |
|      4 |     3 |       2 |       1 |     0.8 |        0.25  |        0.611 |            0.611 |          0.523 |          0.64  |              0.364 |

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

## Subgroups — MIMIC-IV test

| subgroup              |    n |   Mort_Observed |   Mort_WDR |   dMort_WDR |
|:----------------------|-----:|----------------:|-----------:|------------:|
| Age < 65              | 2614 |          0.1963 |     0.1925 |     -0.0037 |
| Age ≥ 65              | 3459 |          0.3264 |     0.3204 |     -0.006  |
| Female                | 2573 |          0.2927 |     0.2876 |     -0.005  |
| Heart failure         | 1883 |          0.3526 |     0.354  |      0.0013 |
| Male                  | 3500 |          0.254  |     0.2488 |     -0.0052 |
| No shock at onset     | 5164 |          0.2548 |     0.2573 |      0.0025 |
| Race: Asian           |  201 |          0.2886 |     0.2895 |      0.0009 |
| Race: Black           |  579 |          0.2729 |     0.2974 |      0.0245 |
| Race: Hispanic        |  204 |          0.1912 |     0.2257 |      0.0345 |
| Race: Other/Unknown   | 1110 |          0.327  |     0.286  |     -0.041  |
| Race: White           | 3979 |          0.2574 |     0.2557 |     -0.0016 |
| Renal disease         | 1426 |          0.364  |     0.3689 |      0.0049 |
| SOFA tertile 1        | 2658 |          0.196  |     0.1989 |      0.0029 |
| SOFA tertile 2        | 1466 |          0.2708 |     0.2691 |     -0.0017 |
| SOFA tertile 3        | 1949 |          0.3715 |     0.3536 |     -0.0178 |
| Septic shock at onset |  909 |          0.3586 |     0.3101 |     -0.0486 |

## Subgroups — eICU-CRD external (quality-filtered)

| subgroup              |    n |   Mort_Observed |   Mort_WDR |   dMort_WDR |
|:----------------------|-----:|----------------:|-----------:|------------:|
| Age < 65              | 3388 |          0.1727 |     0.1732 |      0.0005 |
| Age ≥ 65              | 4529 |          0.2473 |     0.2469 |     -0.0004 |
| Female                | 3777 |          0.2081 |     0.2084 |      0.0003 |
| Heart failure         |  968 |          0.2593 |     0.2725 |      0.0132 |
| Male                  | 4140 |          0.222  |     0.2218 |     -0.0002 |
| No shock at onset     | 7066 |          0.1868 |     0.1941 |      0.0073 |
| Race: Asian           |   80 |          0.1875 |     0.2243 |      0.0368 |
| Race: Black           |  754 |          0.2003 |     0.2063 |      0.0061 |
| Race: Hispanic        |  530 |          0.2566 |     0.253  |     -0.0036 |
| Race: Other/Unknown   |  541 |          0.207  |     0.2094 |      0.0023 |
| Race: White           | 6012 |          0.2147 |     0.2137 |     -0.001  |
| Renal disease         | 1200 |          0.2492 |     0.2646 |      0.0154 |
| SOFA tertile 1        | 3156 |          0.1581 |     0.1533 |     -0.0048 |
| SOFA tertile 2        | 2139 |          0.195  |     0.194  |     -0.001  |
| SOFA tertile 3        | 2622 |          0.3009 |     0.3078 |      0.0069 |
| Septic shock at onset |  851 |          0.4524 |     0.393  |     -0.0594 |

Hospitals with ≥ 30 stays: 39; Δ estimated mortality < 0 in 46% of them.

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