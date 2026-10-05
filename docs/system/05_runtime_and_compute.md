# Run time and compute

Hardware: NVIDIA RTX A2000 12 GB, 24 CPU threads, 32 GB RAM, Windows 11; PyTorch 2.13 (CUDA 13.2),
pandas 3.0.

| Step | Full cohort (run 1, 2026-10-02) |
|---|---|
| s02 cohort extraction (MIMIC-IV + eICU) | 16 min (10.6 + 5.5) |
| s03 EDA | 0.6 min |
| s04 preprocessing (GPU KNN imputer) | 1.6 min |
| s05 GRU encoder | 0.8 min |
| s06 clinician model, coverage, dead-end | 2.6 min |
| s07 all policies × 5 seeds | **147 min** |
| s08 evaluation | 28 min |
| s10 concordance | 3.2 min |
| s11 audits | 0.1 min |
| s09 report | 2.0 min |
| **Total s07–s09** | **3.0 h** |

Measured per-step cost with 5 seeds in parallel (500-step benchmark): ensemble CQL 46–51 ms/step,
ensemble-std α 82 ms/step, single-network CQL 17 ms/step, FQE ≈ 4.6 ms/step, AI Clinician k-means fit
≈ 20 s. The GPU KNN imputer reproduces scikit-learn's `KNNImputer` to 2 × 10⁻⁷.

Durations above are differences of the PC clock and are exact. Absolute times in pipeline logs are
13 h 28 min ahead of real time (the lab PC's clock is set wrong); dates in this repository are corrected.
