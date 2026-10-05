# 0005 — SOFA: undocumented urine output is missing, not anuria

*Date: 2026-10-02*

## Context
Urine output not charted in a window was filled with 0 mL before the SOFA renal component was computed, so undocumented urine scored as anuria (renal SOFA 4). 37.8 % of eICU stays never chart urine (67 % of eICU windows had 0 mL; 20 % in MIMIC-IV). This contradicted the code's own rule (missing components score 0) and mimic-code (creatinine only when urine is unrecorded).

## Decision
Renal SOFA uses urine output only where it was charted in the last 24 h (charted windows scaled to 24 h); the state feature urine_4h keeps 0-fill as in prior work.

## Consequence
≈ 2,500 stays per database had qualified as septic only because of missing urine. Cohorts: MIMIC-IV 32,975 → 30,368 stays (mortality 25.5 % → 27.0 %); eICU 19,955 → 17,489 (19.2 % → 21.2 %). Rewards and the potential Φ (both use SOFA) changed accordingly.
