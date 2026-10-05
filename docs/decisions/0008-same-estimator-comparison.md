# 0008 — Primary Δ against the clinicians' policy under the same estimator

*Date: 2026-10-05*

## Context
Δ vs the observed mortality mixes the policy effect with the estimator's bias (clinicians vs themselves: +0.5 to +1.3 pp).

## Decision
Evaluate π̂_b once per split with the same FQE / WDR and report V̂_k(π_e) − V̂_k(π̂_b) on identical resamples as the primary Δ; keep the old Δ as a secondary column.

## Consequence
Clinicians vs themselves: Δ = 0.00. See [docs/methods/same_estimator_comparison.md](../methods/same_estimator_comparison.md).
