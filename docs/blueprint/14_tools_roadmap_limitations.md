# 12–14. Tools, roadmap and honest limitations

## Tools
- **Data:** the blueprint planned Google BigQuery; the implementation reads the PhysioNet CSV
  downloads directly (pipeline step s01), following the MIT-LCP mimic-code concepts.
- **Code:** Python 3, PyTorch, scikit-learn, statsmodels; d3rlpy for cross-checking.
- **Reproducibility:** fixed seeds; every number in the paper auto-generated from result files.

## Roadmap (blueprint) and status

| Step | Status |
|---|---|
| 1. PhysioNet credentials and data access | ✓ done (credentialing accepted 2026-09-28) |
| 2. Build and test the pipeline on demo subsets and a simulator | replaced by a smoke test on a 10 % sample of the real cohort |
| 3. Extract Sepsis-3 cohorts; check size and mortality against published cohorts | ✓ MIMIC-IV 30,368; eICU 17,489 |
| 4. Replicate the CQL baseline and other baselines; full OPE | ✓ run 1 (2026-10-02) |
| 5. Implement contributions A, B, C; write out full proofs | implemented; **proofs still to write** |
| 6. Ablations, sensitivity, external validation, safety, discordance | ✓ except sensitivity analyses |
| 7. Write the paper (IEEE J-BHI or IEEE TNNLS) | next — see [docs/paper](../paper) |

## Honest limitations (to state in the paper)
- Retrospective data only; OPE estimates are not proof of clinical benefit.
- Unmeasured confounding (bedside assessment not recorded) cannot be fully removed.
- 4-hour aggregation and 25 dose bins simplify real continuous dosing.
- The theoretical results are tabular; deep networks only approximate them.
- Added from the results: importance-sampling estimates of policies that deviate from clinicians have
  ESS 1–5; eICU states are poorly covered by MIMIC-IV training states (median n̂ = 1).
