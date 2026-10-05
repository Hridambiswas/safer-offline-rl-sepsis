# Blueprint vs implementation

Every deviation from the PDF, and why.

| Blueprint | Implementation | Why |
|---|---|---|
| Contributions A, B, C | A, B, C **plus D** (certified deferral, behaviour-anchored policy) | unconstrained Q-policies could not be certified by OPE (ESS 1–5) |
| B: density or ensemble-std estimator | both, plus **bound-matched** α*(s) = ε̂(s)/D̂_CQL(s) | closer to Proposition 2 |
| Extraction via BigQuery | local CSVs from PhysioNet (s01 downloader) | reproducible offline pipeline |
| Develop on demo subsets and a simulator | smoke test on a 10 % sample of the real cohort; simulator removed | project rule: real data only |
| Selection on validation FQE | validation FQE for checkpoints, κ, δ; validation **95 % lower bound** for τ, n_min | certification, not point estimates |
| Report Δ vs clinicians | Δ vs observed mortality **and** vs the clinicians' policy under the same estimator (primary, run 2) | cancels shared estimator bias |
| OPE with γ = 0.99 | γ_eval = 1 | values convert exactly to mortality |
| Baselines incl. Decision Transformer (optional) | DT not implemented; SPIBB-DQN added | SPIBB is the closest "safe improvement" competitor |
| Concordance via Eq. 21 | Eq. 21 plus OVISS-style IPTW concordance with E-values and falsification | modern standard (JAMA 2025) |
| — | guideline-anchored counterfactual audits | toxic mimicry (AMIA 2026) |
| — | TOPSIS + SMAA multi-criteria ranking | the group's specification asks for TOPSIS |
| — | eICU hospital quality filter | external validation must test practice, not charting habits |

Data-quality fixes found while running on the full cohort are logged one per file in
[docs/decisions](../decisions).
