# Run 4 (2026-10-05): pre-registered certified deferral (goals G1 / G4)

- `certification_attempt1_invalid/` — the original pre-registered procedure: impossible certified
  bounds; diagnosed as a violated assumption (decision 0012). Kept as a negative result, not a result.
- `certification_attempt2/` — Amendment 1 (η-robust certificate, A2 guard, real deferral):
  `certificates.csv` (per seed), `frontier.csv` (certified frontier), `candidates_seed<k>.csv`
  (all 1,344 candidates per seed: half-A selection bound, half-B bound, changed decisions).
- `evaluation/` — seed-combined summaries including the deployed policy `ours_cert`.

The report (s09) and concordance/audits (s10, s11) were not regenerated: that run was stopped by the
PC's low-memory guard. Write-up: [docs/paper/G4_results_certified_deferral.md](../../docs/paper/G4_results_certified_deferral.md).
