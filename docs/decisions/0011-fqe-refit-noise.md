# 0011 — FQE re-fit noise is as large as the effects; CIs must include it

*Date: 2026-10-05*

## Context
Run 2 compared every method with the clinicians' policy evaluated by the same estimator. The clinicians'
own row, which should be exactly 0, came out at WDR +0.40 [+0.06, +0.74] (MIMIC-IV test) and
+0.50 [+0.18, +0.78] (eICU); FQE −0.44 and −1.04 pp. Two FQE fits of the same policy (same seed; GPU
kernels are not deterministic) differ by this much, and the paired bootstrap holds each FQE fit fixed, so
the CIs do not include it. The final method's effects (−0.61 to −0.65 pp) are the same size.

## Decision
No mortality effect is claimed until the uncertainty includes FQE re-fit variability. Planned fix:
(1) fit the clinician reference once per training seed (5 fits) instead of once; (2) pair each method seed
with its own reference fit; (3) combine bootstrap and between-fit variance in the CI (total variance =
mean within-fit bootstrap variance + between-fit variance).

## Consequence
Implemented the same day (run 3, s08 + s09 only, 47 min). Simulation coverage 95.5–97.1 %
(old: down to 67.6 %). Final method: MIMIC-IV test -0.70 [-1.55, +0.17], eICU -0.72 [-1.66, +0.22],
eICU all hospitals -0.59 [-1.72, +0.56] pp — consistent direction, no interval excludes 0. The run-2 eICU
"significant" result was an artefact of ignoring re-fit noise. The run-2 FQE result that the naive
"most frequent dose" beats the clinicians by 4.4 pp was single-seed noise too
(5 seeds: -1.14 [-4.95, +2.69] pp).
