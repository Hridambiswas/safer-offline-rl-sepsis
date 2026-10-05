# Run 5 (2026-10-05) — cross-fitted certification of certified deferral

Pre-registered in [docs/paper/analysis_plan_G4.md](../../docs/paper/analysis_plan_G4.md); results and
interpretation in [docs/paper/G4_results_certified_deferral.md](../../docs/paper/G4_results_certified_deferral.md).
Aggregate results only (no patient-level data, no model weights, no bootstrap arrays).

| Folder | Analysis | Code | Status |
|---|---|---|---|
| `amendment2/` | cross-fitted certification, 2 folds × 5 seeds, η = 0.02 primary (confirmatory) | [`pipeline/s14_crossfit.py`](../../pipeline/s14_crossfit.py) | **0 / 10 certified; the A2 guard blocked the selected (non-deferring) candidate in 10 / 10**; deployed policy = clinicians' |
| `amendment3/` | the same, with the guard applied during selection (secondary, post hoc, registered before running) | [`pipeline/s15_crossfit_guarded.py`](../../pipeline/s15_crossfit_guarded.py) | 18 certificates (8 / 7 / 3 pairs at η = 0.01 / 0.02 / 0.05); deployed policies not non-inferior on MIMIC-IV test (WDR +3.49 [−5.60, +9.74] pp) |
| `diagnostic/` | inverting the pre-registered guard: a 95 % lower bound η_L on the clinician model's per-decision error, compared with every certificate's robustness value | [`pipeline/s16_guard_diagnostic.py`](../../pipeline/s16_guard_diagnostic.py) | η_L = 0.070–0.080; **0 of 18 certificates survive** (1 survives a post hoc local check) |

Files per analysis: `summary.md` (C1 certificates; C2 / C3 deployed policy on MIMIC-IV test and eICU),
`certificates.csv` (one row per fold × seed × η), `evaluation.csv` (seed- and fold-combined Δ mortality),
`jobs/job<fold><seed>.json` (per pair: selected candidate, bounds, A2 guard, robustness value, evaluation).
