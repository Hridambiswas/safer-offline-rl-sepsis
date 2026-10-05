# 0003 — Coverage n̂(s): leave-own-stay-out

*Date: 2026-10-02*

## Context
Consecutive 4-h states of one stay lie close together in the encoder space. A training state was counted as covered by its own trajectory, which held-out states never are: in the smoke test, training median n̂ was 21 vs 11 on validation, and only 5.8 % of training states had n̂ < 5 vs 37 % on validation.

## Decision
Ignore neighbours from the same stay both when setting the radius R and when counting training states.

## Consequence
Training and held-out coverage now match (full cohort: medians 20 / 22 / 19 for train / val / test). This matters for B (rare patients were wrongly treated as covered), for D (n_min is set from training quantiles and applied to held-out states) and for SPIBB.
