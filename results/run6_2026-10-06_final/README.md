# Run 6 (2026-10-06) — final protocol: corrected clinician model, final certification rule

The confirmatory analysis of the paper, pre-registered as the final protocol (Amendment 4) in
[docs/paper/analysis_plan_G4.md](../../docs/paper/analysis_plan_G4.md) before it was run; results and
interpretation in [docs/paper/G4_results_certified_deferral.md](../../docs/paper/G4_results_certified_deferral.md).
Aggregate results only (no patient-level data, no model weights, no bootstrap arrays).

| Folder | Content | Code |
|---|---|---|
| `certificates/` | 2 folds × 5 seeds; corrected clinician model (s17 V5); guard at c = 50 in selection and certification; fresh folds — **0 / 10 certified, bounds +0.13 to +0.20 pp, guard passed for all 216 candidates** | [`pipeline/s18_final_certification.py`](../../pipeline/s18_final_certification.py) |
| `where_d_acts/` | where the selected (uncertified) candidates would act on MIMIC-IV test: state and dose shift at the changed decisions | [`pipeline/s19_where_d_acts.py`](../../pipeline/s19_where_d_acts.py) |

The clinician-model study that chose the corrected model is in [`results/behavior_study/`](../behavior_study/).
