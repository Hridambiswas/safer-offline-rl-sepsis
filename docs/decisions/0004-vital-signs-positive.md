# 0004 — Vital signs must be > 0; shock index needs SBP > 0

*Date: 2026-10-02*

## Context
Plausibility ranges allowed 0 for HR, SBP, DBP, MAP, RR and SpO₂. A charted 0 is a disconnected sensor; 13 MIMIC-IV and 1 eICU window had SBP = 0, giving an infinite shock index. One ∞ made the column mean infinite, the whole column non-finite after scaling, and the GRU encoder loss NaN from epoch 1.

## Decision
Lower bound 1 for these vitals (MIT-LCP mimic-code requires > 0); shock index only where SBP > 0; the preprocessor treats ±∞ as missing; s04 stops if any tensor is non-finite; the encoder raises a clear error if its loss is never finite.

## Consequence
The full-data encoder trains normally (best epoch 12, validation SOFA correlation 0.992).
