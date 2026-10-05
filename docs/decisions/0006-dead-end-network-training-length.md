# 0006 — Dead-end network training length kept at 10,000 steps

*Date: 2026-10-02*

## Context
First-step dead-end risk predicts mortality with AUROC 0.51 (MIMIC-IV test). With γ = 1 and a hard target copy every 1,000 steps, the death signal moves back one 4-h step per copy; 10 copies cannot reach the first steps of an 18-step stay.

## Decision
Tested on validation and test: 40,000 steps raise the first-step AUROC to 0.60–0.62, but all-step AUROC slightly falls (0.739 → 0.730) and the risk becomes more optimistic (mean 5.4 % → 2.9 %, observed mortality 27 %). Not clearly better, so the setting is unchanged and the trade-off is reported.

## Consequence
Open question for the paper: a distributional dead-end estimator (Killian et al., TMLR 2023) or more frequent target updates.
