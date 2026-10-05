# 0009 — Softening deterministic policies for OPE: rejected

*Date: 2026-10-05*

## Context
Proposed to raise the ESS (1–5) of deterministic policies by evaluating ε-softened versions.

## Decision
Measured on the validation split only: uniform ε = 0.1 or mixing with π̂_b for ε up to 0.5 keeps ESS at 1–4 (agreement with clinicians only 10–36 % per step over ~11 steps). Not implemented.

## Consequence
Instead: ESS < 30 flagged † and read through FQE; fixed float32 overflow in the cumulative ratios (ESS = NaN for the random policy).
