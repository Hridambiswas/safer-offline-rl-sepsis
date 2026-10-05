# Same-estimator comparison with the clinicians (run 2)

Run 1 reported Δ = V̂_k(π_e) − (observed return). But the estimators are biased: evaluating the
clinicians' own policy π̂_b gave +0.5 pp (WDR, MIMIC-IV test), +1.1 pp (WDR, eICU) and up to +1.3 pp
(FQE, eICU all hospitals) instead of 0. Differences below ~1 pp were therefore not interpretable.

Run 2 makes the **primary** comparison
$$r_k(\pi_e) = \hat V_k(\pi_e) - \hat V_k(\hat\pi_b),\qquad k\in\{\text{WIS},\text{FQE},\text{WDR}\}$$
on identical bootstrap resamples, where $\hat V_k(\hat\pi_b)$ uses the same estimator with the same
settings: ρ ≡ 1 for WIS (equal to the observed return), FQE refitted for π̂_b once per split, and WDR
with that FQE as control variate. Whatever bias the estimator has for policies near practice cancels.

Check: the clinicians' policy compared with itself gives Δ = 0.00 [−0.01, +0.00] in the smoke test
(300 FQE steps). On the full data (10,000 steps) it gives WDR +0.40 [+0.06, +0.74] (MIMIC-IV test) and
+0.50 [+0.18, +0.78] (eICU), FQE −0.44 and −1.04 pp: two FQE fits of the same policy (same seed, GPU
non-determinism) differ by this much. The bootstrap CIs hold the FQE fit fixed, so they miss this source
of variance — [decision 0011](../decisions/0011-fqe-refit-noise.md).

**Run 3:** the reference is re-fitted with every evaluation seed and method seed k is compared with
reference fit k (common random numbers); the CIs then include the spread between seeds
([paired_bootstrap.md](paired_bootstrap.md)). The clinicians' self-comparison is exactly 0 by
construction; the re-fit noise shows in every other method's between-seed spread.

Code: `clinician_reference`, `_paired` in [`src/rlsepsis/eval/ope.py`](../../src/rlsepsis/eval/ope.py);
`make_references` in [`pipeline/s08_evaluate.py`](../../pipeline/s08_evaluate.py). The run-1 style
Δ vs observed mortality is still reported (`dMort_*` columns).
