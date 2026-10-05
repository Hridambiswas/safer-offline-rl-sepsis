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
Changes s08 only (no retraining); about 45 minutes per evaluation run. Required before goal G1's empirical
certificate can be matched to the theorem.
