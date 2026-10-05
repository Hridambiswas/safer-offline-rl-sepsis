# 4.1 The decision problem as a Markov Decision Process

Every 4 hours we take a snapshot of the patient (the **state**), the doctor picks a dose (the
**action**), the patient changes, and we give a score (the **reward**). The model learns which action
leads to the best long-run score.

$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$$

## State $s_t \in \mathbb{R}^{47}$
- **Static (4):** age, gender, weight, Charlson comorbidity index
- **Vitals (9):** heart rate, systolic / diastolic / mean arterial pressure, respiratory rate,
  temperature, SpO₂, GCS, shock index
- **Labs (27):** K, Na, Cl, glucose, BUN, creatinine, Mg, Ca, ionised Ca, HCO₃, AST, ALT, bilirubin,
  albumin, haemoglobin, WBC, platelets, PTT, PT, INR, pH, PaO₂, PaCO₂, base excess, lactate, FiO₂,
  PaO₂/FiO₂
- **Context (7):** mechanical ventilation, urine output (4 h and cumulative), cumulative fluid input,
  cumulative fluid balance, SOFA, SIRS

Preprocessing: implausible values removed; within-window mean (sum for urine; last value for GCS);
forward fill then KNN imputation; log(1 + x) for heavy-tailed labs; z-scoring with training-set
statistics. Full dictionary: [docs/data/03_feature_dictionary.md](../data/03_feature_dictionary.md).

## Action $a_t \in \{0, \dots, 24\}$
Fluid bin $f \in \{0..4\}$ (total IV fluid over the 4-h window, mL) and vasopressor bin
$v \in \{0..4\}$ (maximum norepinephrine-equivalent rate, mcg/kg/min), combined as $a = 5v + f$.
Bin 0 = no drug; bins 1–4 = quartiles of the non-zero doses in the training set (this removes the
"> 2000 mL" vs "> 1000 mL" inconsistency of the original specification). Achieved edges:
[docs/data/04_actions_and_dose_bins.md](../data/04_actions_and_dose_bins.md).

## Original reward (Eq. 1, replicated exactly)
$$R(s_t,a_t,s_{t+1}) = \pm 15\cdot\mathbb{1}[t+1=T] - 0.5\max(\Delta\mathrm{SOFA},0) - 0.1\max(65-\mathrm{MAP}_{t+1},0) - 0.2(\mathrm{Lac}_{t+1}-\mathrm{Lac}_t)$$

Discount $\gamma = 0.99$.

Implementation: [`src/rlsepsis/data/windows.py`](../../src/rlsepsis/data/windows.py),
[`src/rlsepsis/data/preprocess.py`](../../src/rlsepsis/data/preprocess.py).
