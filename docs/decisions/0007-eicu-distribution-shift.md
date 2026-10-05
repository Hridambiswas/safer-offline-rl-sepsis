# 0007 — eICU states are poorly covered by MIMIC-IV training states

*Date: 2026-10-02*

## Context
Median coverage n̂ is 1 on eICU vs 19–22 on MIMIC-IV splits; 69 % of eICU states have n̂ < 5.

## Decision
Diagnosed, not changed: the gap is already in the raw 47 features (median n̂ = 1 there too), so the encoder does not create it. Largest standardised mean differences eICU − MIMIC: Charlson −0.93 (eICU's diagnosis table holds active ICU problems, not full comorbidity coding), urine output −0.91 (undocumented urine), albumin −0.76, ventilation −0.48.

## Consequence
Consequence: Contribution D defers to the clinicians on most eICU decisions (safe, but the external effect is small). Fix to consider: comorbidities from eICU `pastHistory` instead of `diagnosis`.
