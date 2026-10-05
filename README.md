# Safer Offline Reinforcement Learning for Sepsis Dosing

Conservative offline reinforcement learning for 4-hourly **IV fluid and vasopressor dosing** in sepsis,
trained on **MIMIC-IV v3.1** (30,368 ICU stays) and externally validated on **eICU-CRD v2.0** (17,489
stays, 197 hospitals). Group 3 — Sepsis Treatment Optimization. Target journal: **IEEE TNNLS**.

> **No patient data is in this repository.** MIMIC-IV and eICU are credentialed PhysioNet databases;
> the data use agreement forbids sharing them or anything derived at patient level. Everything here is
> code, documentation and aggregate results. See [docs/data/01_data_access_and_dua.md](docs/data/01_data_access_and_dua.md).

## What the project does

| | Contribution | One line | Docs |
|---|---|---|---|
| A | Policy-invariant reward | potential-based shaping with a clinical potential Φ (SOFA, lactate, MAP) instead of the original intermediate penalties | [blueprint §5](docs/blueprint/07_contribution_A_policy_invariant_reward.md) |
| B | Coverage-adaptive conservatism α(s) | CQL caution matched to the CQL bound: more where data are thin | [blueprint §6](docs/blueprint/08_contribution_B_coverage_adaptive_alpha.md) |
| C | Dose-distance-aware penalty | far-from-practice doses are penalised more than near ones | [blueprint §7](docs/blueprint/09_contribution_C_dose_distance_penalty.md) |
| D | Certified deferral | a behaviour-anchored policy that changes a dose only where the data cover the state and the pessimistic gain is positive | [architecture ⑥](docs/architecture/06_decision_rule_and_certified_deferral.md) |

Compared on identical data, features, actions and splits with 15 baselines and ablations: naive rules,
clinicians, behaviour cloning, Dueling DDQN (Raghu 2017), AI Clinician (Komorowski 2018), CQL
(Kaushik 2022), Factored CQL (Tang 2022), discrete BCQ, discrete IQL, SPIBB-DQN, and the ablation
ladder GRU → ensemble → A → B → C → dead-end filter → D.

## Results so far (run 1, 2026-10-02)

| | MIMIC-IV test (n = 6,073) | eICU external (n = 7,917) |
|---|---|---|
| Clinicians' observed mortality | 27.04 % | 21.54 % |
| Ours (final), estimated mortality | 26.51 % | 21.54 % |
| Δ vs clinicians [95 % CI] | −0.52 pp [−1.53, +0.44] | 0.00 pp [−0.68, +0.71] |
| Effective sample size | 1,047 | 2,673 |
| Unconstrained deep RL baselines, ESS | 1.2–4.8 | 1.1–3.0 |

**Honest reading:** no method beats the clinicians under honest off-policy evaluation. The final
method is the only learned policy whose estimate can be trusted, and its interval excludes large harm,
but it behaves almost like the clinician model. Contributions A–C show no measurable effect. Full
report: [results/run1_2026-10-02/REPORT.md](results/run1_2026-10-02/REPORT.md); what can and cannot be
claimed: [docs/paper/claims_supported_by_results.md](docs/paper/claims_supported_by_results.md).

## Run 2 (2026-10-05): upgraded evaluation

Δ against the clinicians' policy under the **same** estimator, ESS flags, a deviation–benefit frontier
for D and subgroup CIs ([docs/methods](docs/methods); report:
[results/run2_2026-10-05/REPORT.md](results/run2_2026-10-05/REPORT.md)).

| Ours (final) | MIMIC-IV test | eICU (quality-filtered) | eICU (all hospitals) |
|---|---|---|---|
| Δ mortality, WDR [95 % CI] | −0.65 pp [−1.39, +0.03] | **−0.61 pp [−1.09, −0.14]** | −0.41 pp [−1.02, +0.08] |
| P(better than clinicians) | 0.79 | 0.82 | 0.66 |
| ESS | 1,047 | 2,673 | 7,101 |

**Deviation–benefit frontier (goal G4):** moving 4–6 % of the clinicians' dosing probability (τ = 3 → 2)
keeps ESS in the hundreds and gives larger estimated benefits on eICU (τ = 3: −1.37 [−2.62, −0.39];
τ = 2: −4.91 [−8.61, −0.44]); beyond ~10 % (τ ≤ 1) the evidence runs out (ESS 3–45). On MIMIC-IV test
the same band gives −0.6 to −0.8 pp with CIs touching 0.

**Caveat found by run 2:** re-fitting FQE on the *same* policy moves WDR by 0.4–0.5 pp and FQE by up to
1 pp — as large as the effects above — and the bootstrap CIs do not include this. Until the CIs include
FQE re-fit variability, none of these effects is claimed
([decision 0011](docs/decisions/0011-fqe-refit-noise.md)).

## Roadmap to TNNLS — primary goals
1. **G1** Certified deferral as a theorem: a high-probability guarantee of never being worse than the clinicians.
2. **G2** Complete proofs for B and C.
3. **G3** One controlled-simulator experiment, labelled method validation only.
4. **G4** Use the τ frontier to show where certified improvement is possible.

Details and the readiness assessment: [docs/paper/](docs/paper).

## Repository structure

```
├── configs/default.yaml           every hyperparameter (follows the blueprint)
├── run_pipeline.py                runs / resumes the pipeline (--check, --smoke, --from)
├── START_PIPELINE.bat             double-click runner (Windows)
├── pipeline/                      s01 download … s11 audits (one script per step)
├── src/rlsepsis/
│   ├── data/                      MIMIC-IV and eICU extraction, 4-h windows, preprocessing
│   ├── models/                    GRU encoder, Q-networks, clinician model, coverage
│   ├── algos/                     CQL + A/B/C/D, baselines (BCQ, IQL, SPIBB, AI Clinician, dead-end)
│   └── eval/                      off-policy evaluation, safety metrics, TOPSIS / SMAA
├── docs/
│   ├── blueprint/                 the blueprint PDF + one summary per section (all equations)
│   ├── architecture/              every network and the decision rule
│   ├── system/                    pipeline, training procedure, evaluation workflow, run time
│   ├── data/                      cohort, 47 features, dose bins, rewards, data access rules
│   ├── methods/                   OPE, same-estimator Δ, ESS, TOPSIS, SMAA, concordance, audits
│   ├── literature/                22 related papers, results quoted from their abstracts
│   ├── decisions/                 one file per decision / data-quality fix
│   └── paper/                     TNNLS roadmap, readiness, supported claims
├── figures/
│   ├── blueprint/                 blueprint figures recreated from their formulas
│   ├── eda/ features/ encoder/    cohort and model figures
│   └── results/                   evaluation figures (run 2)
└── results/
    ├── cohort/                    Table 1, dose bins, rewards, hospital filter (aggregate)
    ├── run1_2026-10-02/           report, tables, figures, OPE, TOPSIS/SMAA, concordance, audits
    └── training_logs/             per method and seed: validation curves and selected settings
```

## Run it (needs your own PhysioNet credential)
```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python pipeline\s01_download_data.py --full     # ~15 GB, credentialed
.venv\Scripts\python run_pipeline.py --check
.venv\Scripts\python run_pipeline.py --smoke                  # 5-min crash test on a 10 % sample
START_PIPELINE.bat                                            # full run, ~3.5 h on one RTX A2000
```
Every number in the reports is generated from result files by `pipeline/s09_report.py`.

## Data citations
- Johnson et al., MIMIC-IV, *Scientific Data* 10:1, 2023.
- Pollard et al., The eICU Collaborative Research Database, *Scientific Data* 5:180178, 2018.
- Goldberger et al., PhysioBank, PhysioToolkit, and PhysioNet, *Circulation* 101(23), 2000.
