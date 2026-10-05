# Same-estimator comparison with the clinicians (run 2)

Run 1 reported Δ = V̂_k(π_e) − (observed return). But the estimators are biased: evaluating the
clinicians' own policy π̂_b gave +0.5 pp (WDR, MIMIC-IV test), +1.1 pp (WDR, eICU) and up to +1.3 pp
(FQE, eICU all hospitals) instead of 0. Differences below ~1 pp were therefore not interpretable.

Run 2 makes the **primary** comparison
$$r_k(\pi_e) = \hat V_k(\pi_e) - \hat V_k(\hat\pi_b),\qquad k\in\{\text{WIS},\text{FQE},\text{WDR}\}$$
on identical bootstrap resamples, where $\hat V_k(\hat\pi_b)$ uses the same estimator with the same
settings: ρ ≡ 1 for WIS (equal to the observed return), FQE refitted for π̂_b once per split, and WDR
with that FQE as control variate. Whatever bias the estimator has for policies near practice cancels.

Check: the clinicians' policy compared with itself gives Δ = 0.00 [−0.01, +0.00] (smoke test).

Code: `clinician_reference`, `_paired` in [`src/rlsepsis/eval/ope.py`](../../src/rlsepsis/eval/ope.py);
`make_references` in [`pipeline/s08_evaluate.py`](../../pipeline/s08_evaluate.py). The run-1 style
Δ vs observed mortality is still reported (`dMort_*` columns).
