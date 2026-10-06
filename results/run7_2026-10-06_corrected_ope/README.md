# Run 7 (2026-10-06) — off-policy evaluation with the corrected clinician model (sensitivity)

The method comparison and the frontier of runs 3–4 used the original clinician model, which the clinician-
model study ([`results/behavior_study/`](../behavior_study/)) showed to be under-confident on repeating the
previous dose. Aggregate summaries only.

| Folder | Content | Code |
|---|---|---|
| `evaluation_v5/` | every saved policy re-evaluated with the corrected model; nothing else changed | [`pipeline/s21_ope_v5.py`](../../pipeline/s21_ope_v5.py) |
| `reanchored_D/` | D (frontier and selected τ) rebuilt anchored to the corrected model and evaluated with it | [`pipeline/s22_frontier_v5.py`](../../pipeline/s22_frontier_v5.py) |
| `combined/` | the table used by manuscript version B: `evaluation_v5` for all methods except D, `reanchored_D` for D | — |

Findings: conclusions about the unconstrained methods are unchanged (≤ 17 effective patients); D's original
frontier was an artefact of the shared model error (7–15 effective patients when evaluated with the corrected
model); re-anchored D is estimable with thousands and estimates small benefits that the certificate cannot
certify. Details: [docs/paper/G4_results_certified_deferral.md](../../docs/paper/G4_results_certified_deferral.md).
