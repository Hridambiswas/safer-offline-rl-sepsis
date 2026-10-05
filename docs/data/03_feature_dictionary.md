# Feature dictionary — the 47 state features

4 static + 9 vitals + 27 labs + 7 context = 47
([`src/rlsepsis/data/common.py`](../../src/rlsepsis/data/common.py)). † = log(1 + x) before z-scoring.

| Group | Feature(s) | Definition | Plausible range |
|---|---|---|---|
| Static | `age` | years (eICU '> 89' → 90) |  |
| Static | `gender` | male = 1 |  |
| Static | `weight` | kg, first charted | 25–300 |
| Static | `charlson` | Charlson index from ICD codes |  |
| Vital | `hr` | heart rate, window mean | 1–300 |
| Vital | `sbp / dbp / map` | arterial pressures (invasive or non-invasive), mean | 1–300 / 1–250 / 1–250 |
| Vital | `rr` | respiratory rate | 1–80 |
| Vital | `temp` | °C | 25–45 |
| Vital | `spo2` | % | 1–100 |
| Vital | `gcs` | last value in window | 3–15 |
| Vital | `shock_index` | HR / SBP (only if SBP > 0) | derived |
| Lab | `potassium, sodium, chloride, glucose†, bun†, creatinine†, magnesium, calcium, ionized_calcium, hco3` | window mean | see `PLAUSIBLE` |
| Lab | `ast†, alt†, bilirubin†, albumin, hemoglobin, wbc†, platelets†, ptt†, pt†, inr†` | window mean | see `PLAUSIBLE` |
| Lab | `ph, pao2, paco2, base_excess, lactate†, fio2` | window mean | see `PLAUSIBLE` |
| Lab | `pf_ratio†` | PaO₂ / FiO₂ (FiO₂ = 0.21 if not ventilated and missing) | derived |
| Context | `mechvent` | ventilation during the window (procedures / airway documentation) | 0/1 |
| Context | `urine_4h†, urine_cum†` | urine output in the window / cumulative (0 if not charted) | mL |
| Context | `fluid_in_cum†` | IV fluid given **before** the window (the current window is the action) | mL |
| Context | `fluid_balance_cum` | fluid_in_cum − urine output before the window | mL |
| Context | `sofa` | SOFA (see cohort definition) | 0–24 |
| Context | `sirs` | SIRS criteria count | 0–4 |

## Processing order
1. Implausible values removed (`PLAUSIBLE` ranges; vital signs must be > 0 — [decision 0004](../decisions/0004-vital-signs-positive.md)).
2. Window aggregation: mean (sum for urine, last value for GCS).
3. Measurement mask `m_<var>` and hours since last measurement `tau_<var>` (capped at 72 h) for the 38
   directly measured variables — inputs of the GRU encoder.
4. Forward fill within the stay.
5. KNN imputation (k = 10, nan-Euclidean distance, 20,000 training reference rows) fitted on MIMIC-IV
   training rows only; GPU implementation identical to scikit-learn's `KNNImputer`.
6. log(1 + x) for the † variables, then z-scoring with training statistics. ±∞ are treated as missing,
   and s04 stops if any tensor is non-finite.
