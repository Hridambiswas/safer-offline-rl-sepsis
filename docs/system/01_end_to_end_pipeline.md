# End-to-end pipeline (blueprint Fig. 1)

```mermaid
flowchart LR
    M["MIMIC-IV v3.1<br/>one hospital"] --> C["Sepsis-3 cohort"]
    C --> W["4-h windows,<br/>clean, impute"]
    W --> MDP["MDP: state,<br/>25 doses, reward"]
    MDP --> T["Train models<br/>baselines + A + B + C (+ D)"]
    T --> O["Offline evaluation<br/>WIS, WDR, FQE, safety"]
    E["eICU-CRD v2.0<br/>208 hospitals"] --> X["External test<br/>on eICU"]
    T --> X
    O --> F["Figures and tables<br/>auto-generated for the paper"]
    X --> F
```

The model is trained only on MIMIC-IV; eICU is used only for the external test.

## Pipeline steps ([`run_pipeline.py`](../../run_pipeline.py))

| Step | Script | What it does |
|---|---|---|
| s01 | [`s01_download_data.py`](../../pipeline/s01_download_data.py) | download the 29 credentialed tables from PhysioNet (resumable, parallel byte ranges) |
| s02 | [`s02_build_cohort.py`](../../pipeline/s02_build_cohort.py) | Sepsis-3 cohorts and 4-h MDP steps for both databases |
| s03 | [`s03_eda.py`](../../pipeline/s03_eda.py) | Table 1, missingness, distributions, mortality vs severity |
| s04 | [`s04_preprocess.py`](../../pipeline/s04_preprocess.py) | splits, eICU quality filter, KNN imputation, scaling, dose bins, rewards |
| s05 | [`s05_pretrain_encoder.py`](../../pipeline/s05_pretrain_encoder.py) | GRU encoder pre-training, then frozen |
| s06 | [`s06_support_models.py`](../../pipeline/s06_support_models.py) | clinician model, coverage n̂, dead-end network |
| s07 | [`s07_train_policies.py`](../../pipeline/s07_train_policies.py) | all policies × 5 seeds in parallel; validation-only selection; τ frontier |
| s08 | [`s08_evaluate.py`](../../pipeline/s08_evaluate.py) | OPE with paired CIs, safety, subgroups, hospitals |
| s10 | [`s10_concordance.py`](../../pipeline/s10_concordance.py) | OVISS-style concordance with E-values and falsification |
| s11 | [`s11_audit.py`](../../pipeline/s11_audit.py) | guideline-anchored counterfactual audits |
| s09 | [`s09_report.py`](../../pipeline/s09_report.py) | TOPSIS + SMAA, figures, `REPORT.md`, paper tables |

`START_PIPELINE.bat` runs or resumes everything (progress is stored after every step);
`run_pipeline.py --smoke` crash-tests s03–s09 on a 10 % sample of the real cohort and deletes the
outputs.
