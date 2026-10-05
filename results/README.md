# Results

All numbers are **aggregate** (cohort counts, rates, model metrics, confidence intervals). Nothing
patient-level is stored here (PhysioNet DUA — see [docs/data/01_data_access_and_dua.md](../docs/data/01_data_access_and_dua.md)).

| Folder | Content |
|---|---|
| [cohort/](cohort) | cohort summary, Table 1, missingness, dose bin edges, action distribution, reward analysis, eICU hospital filter |
| [run1_2026-10-02/](run1_2026-10-02) | first full run: `REPORT.md`, paper tables, figures, OPE summaries per split, subgroups, TOPSIS + SMAA, concordance, audits |
| run2_2026-10-05/ | upgraded evaluation: same-estimator Δ, ESS flags, τ frontier, subgroup CIs (added when the run finishes) |
| [training_logs/](training_logs) | per method and seed: validation-score history, selected κ / δ / τ / n_min, deferral rates; encoder history; support-model metrics |

## Run 1 in one table (MIMIC-IV test, n = 6,073; observed mortality 27.04 %)

| Method | Est. mortality (WDR) | Δ vs observed [95 % CI] | ESS |
|---|---|---|---|
| Clinicians (observed) | 27.57 % | +0.53 [−0.24, +1.30] | 6,073 |
| CQL α = 0.1 (replication) | 19.46 % | −7.58 [−20.98, +9.38] | 1.3 |
| SPIBB-DQN | 22.96 % | −4.08 [−12.87, +7.03] | 11.7 |
| + A + B + C | 22.10 % | −4.94 [−24.04, +8.69] | 1.3 |
| **Ours (final): + certified deferral D** | 26.51 % | **−0.52 [−1.53, +0.44]** | **1,047** |

Full tables: [`run1_2026-10-02/REPORT.md`](run1_2026-10-02/REPORT.md).

## About dates and times
The lab PC's system clock runs **13 h 28 min fast** (measured 2026-10-05 against the GitHub, Google and
Cloudflare servers). Dates in this repository and its commit history are corrected to the real date
(IST). Times printed inside pipeline logs and training logs come from the PC clock and are not
corrected.
