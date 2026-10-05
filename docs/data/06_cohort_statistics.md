# Cohort statistics

## Table 1 (medians [IQR] or %)

| | MIMIC-IV All | MIMIC-IV Survived | MIMIC-IV Died | eICU-CRD All | eICU-CRD Survived | eICU-CRD Died |
|---|---|---|---|---|---|---|
| Stays (n) | 30,368 | 22,183 | 8,185 | 17,489 | 13,789 | 3,700 |
| Age, years | 67.0 [56.0–79.0] | 66.0 [54.0–76.0] | 73.0 [62.0–83.0] | 68.0 [56.0–79.0] | 67.0 [55.0–78.0] | 72.0 [61.0–82.0] |
| Male | 57.6% | 58.4% | 55.4% | 52.8% | 52.9% | 52.5% |
| Weight, kg | 78.7 [65.8–94.0] | 80.0 [67.2–95.3] | 74.7 [62.0–89.5] | 77.6 [63.9–95.8] | 78.5 [64.8–97.0] | 75.0 [61.8–91.5] |
| Charlson index | 3.0 [1.0–4.0] | 2.0 [1.0–4.0] | 4.0 [2.0–6.0] | 0.0 [0.0–2.0] | 0.0 [0.0–2.0] | 1.0 [0.0–2.0] |
| SOFA at first step | 2.0 [0.0–4.0] | 2.0 [0.0–4.0] | 3.0 [1.0–5.0] | 2.0 [1.0–4.0] | 2.0 [1.0–4.0] | 3.0 [1.0–5.0] |
| Lactate, mmol/L | 1.8 [1.3–2.8] | 1.7 [1.2–2.6] | 2.2 [1.4–3.8] | 2.0 [1.3–3.6] | 1.8 [1.2–3.0] | 3.3 [1.9–6.3] |
| MAP, mmHg | 79.0 [70.0–89.0] | 79.2 [71.0–89.5] | 77.3 [68.0–88.5] | 71.6 [63.2–82.6] | 72.4 [64.0–83.7] | 69.0 [61.0–78.3] |
| Mechanical ventilation (any) | 54.5% | 55.0% | 53.4% | 29.3% | 24.6% | 46.6% |
| Vasopressor (any) | 41.9% | 39.9% | 47.4% | 34.6% | 30.0% | 51.8% |
| IV fluid in window, L | 2.4 [0.7–4.4] | 2.5 [0.7–4.3] | 2.2 [0.5–4.7] | 0.0 [0.0–2.5] | 0.0 [0.0–2.5] | 0.0 [0.0–2.6] |
| 4-h steps | 13.0 [9.0–13.0] | 12.0 [8.0–13.0] | 13.0 [10.0–13.0] | 12.0 [9.0–13.0] | 12.0 [10.0–13.0] | 12.0 [8.0–13.0] |
| Mortality | 27.0% | 0.0% | 100.0% | 21.2% | 0.0% | 100.0% |

Source: [`results/cohort/eda/table1.csv`](../../results/cohort/eda/table1.csv). Differences that
matter for external validation: eICU charts far less IV fluid (median 0 L per window), has a lower
Charlson index (comorbidities are under-coded in eICU's diagnosis table) and less ventilation.

## Splits

| Split | Stays | 4-h transitions | Mortality |
|---|---|---|---|
| MIMIC-IV train (70 %) | 21,258 | 241,947 | 27.1 % |
| MIMIC-IV validation (10 %) | 3,037 | 34,754 | 25.6 % |
| MIMIC-IV test (20 %) | 6,073 | 70,004 | 27.0 % |
| eICU, quality-filtered hospitals | 7,917 | 88,501 | 21.5 % |
| eICU, all hospitals | 17,489 | 196,658 | 21.2 % |

## eICU hospital quality filter
External validation must test clinical practice, not charting habits: hospitals with ≥ 10 sepsis stays
and IV fluid charted for ≥ 50 % of them — **57 of 197** hospitals pass (MIMIC-IV reference: 89 % of
stays have IV fluid charted). Per-hospital table:
[`results/cohort/features/eicu_hospital_quality.csv`](../../results/cohort/features/eicu_hospital_quality.csv).

## Figures
[distributions by outcome](../../figures/eda/distributions_by_outcome.png) ·
[dose distributions](../../figures/eda/dose_distributions.png) ·
[feature correlation](../../figures/eda/feature_correlation.png) ·
[missingness](../../figures/eda/missingness.png) ·
[mortality vs severity](../../figures/eda/mortality_vs_severity.png) ·
[trajectory lengths](../../figures/eda/trajectory_lengths.png)
