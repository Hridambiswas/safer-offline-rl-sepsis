# Data flow and artifacts

Paths are relative to the working project (`<dataset>` = `full` or `smoke`). Items marked 🔒 contain
patient-level data or are derived at patient level: they stay on the credentialed machine and are
**never** in this repository.

| Step | Reads | Writes |
|---|---|---|
| s01 | PhysioNet (credentialed) | 🔒 `data/raw/{mimic-iv,eicu-crd}/*.csv.gz` |
| s02 | 🔒 raw tables | 🔒 `data/interim/<ds>/{mimic,eicu}_windows.pkl`; `results/<ds>/cohort_summary.csv` |
| s03 | 🔒 windows | `results/<ds>/eda/*.csv`, `figures/<ds>/eda/*.png` |
| s04 | 🔒 windows | 🔒 `data/processed/<ds>/{train,val,test,eicu,eicu_all}.npz`, `meta_*.csv`, `preprocessor.pkl`; `results/<ds>/features/*.csv` |
| s05 | 🔒 tensors | 🔒 `models/<ds>/encoder.pt`, `data/processed/<ds>/Z_*.npy`; `results/<ds>/encoder/history.csv` |
| s06 | 🔒 tensors, Z | 🔒 `models/<ds>/{behavior.pt, deadend.pt, coverage.npz}`, `pib_*.npy`, `qdead_*.npy`, `nhat_*.npy`; `results/<ds>/support_models.json` |
| s07 | 🔒 all of the above | 🔒 `results/<ds>/policies/<method>/seed<k>.npz` (recommended doses per patient-step); `seed<k>.json` (training log) |
| s08 | 🔒 policies, tensors | 🔒 `evaluation/reference_<split>_seed<k>.npz`; `evaluation/runs/*.json`, `runs/*_boot.npz` (bootstrap replicates of each Δ), `summary_*.csv`, `subgroups_*.csv`, `all_runs.csv` |
| s10 | 🔒 policies, tensors | `results/<ds>/concordance/*.csv` |
| s11 | 🔒 models | `results/<ds>/audit/audit.csv` |
| s09 | aggregate results | `results/<ds>/REPORT.md`, `topsis_*.csv`, `smaa_*.csv`, `paper/<ds>/{tables,figures}` |

What this repository contains: the code, every aggregate table and figure, and the training logs
(JSON per method and seed: validation scores, selected hyperparameters, deferral rates).
