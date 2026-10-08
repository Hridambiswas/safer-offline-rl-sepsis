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

## Where things stand (2026-10-08)

**Paper:** complete 10-page draft with a 5-page supplement in [`paper/manuscript/`](paper/manuscript/)
([main text](paper/manuscript/main.pdf), [supplement](paper/manuscript/supplement.pdf)). Off-policy evaluation
uses the corrected clinician model throughout, with D re-anchored to it (authors' decision, 2026-10-08;
[run 7](results/run7_2026-10-06_corrected_ope/)). Figures in [`paper/figures_pub/`](paper/figures_pub/).
**Full version** without page limit — every analysis, 32 pages, 24 figures, 26 tables, all proofs — in
[`paper/manuscript_full/`](paper/manuscript_full/) ([PDF](paper/manuscript_full/main.pdf)). For Overleaf,
`python paper/make_overleaf_zip.py` builds an upload zip of each version (IEEE two-column Transactions format).
Roadmap and progress: [docs/paper/tnnls_roadmap.md](docs/paper/tnnls_roadmap.md).

| Question | Answer | Evidence |
|---|---|---|
| Does any learned policy beat the clinicians? | **No one can tell.** Sixteen learned policies (8 baselines, 8 ablations) rest on ≤ 17 effective patients; every 95 % CI is 9–63 pp wide and includes 0 | [run 7](results/run7_2026-10-06_corrected_ope/), paper Table II |
| How much improvement can the data support near current practice? | Estimated, not certified: a few tenths of a pp. D re-anchored to the corrected clinician model at τ ≥ 1 moves ≤ 9 % of the clinicians' dose probability; estimated −0.14 to −0.79 pp (MIMIC-IV test) and −0.02 to −1.90 pp (eICU) with 1,360–5,415 effective patients — the size of WDR's bias in the simulator | paper Fig. 4 (τ frontier), [run 7](results/run7_2026-10-06_corrected_ope/) |
| Is D guaranteed not to be worse than the clinicians? | **Yes, with probability ≥ 95 %**, also with an imperfect clinician model (per-decision error ≤ η) | [Theorems 1–2](docs/theory/G1_certified_deferral_theorem.md) |
| Can an improvement be certified on MIMIC-IV? | Not with 1,519 certification stays (pre-registered): 0 of 5 seeds; the method deploys the clinicians' policy, non-inferior on MIMIC-IV test (+0.02 [−0.31, +0.37] pp) and eICU (+0.13 [−0.19, +0.44] pp) | [G4 results](docs/paper/G4_results_certified_deferral.md), [run 4](results/run4_2026-10-05_certified/) |
| With 4 × more data (cross-fitting, Amendment 2)? | **Still no.** 0 of 10 (fold, seed) pairs certified: selection picked a non-deferring candidate whose weights exploit the clinician model's error, and the guard blocked it 10 / 10 | [run 5](results/run5_2026-10-05_crossfit/), [G4 results](docs/paper/G4_results_certified_deferral.md) |
| And with the guard applied during selection (Amendment 3, post hoc)? | 18 certificates, but **none survives**: inverting the guard shows the clinician model errs by ≥ 7–8 % per decision (95 %), above every certificate's robustness value; the clinician model is the bottleneck | [diagnostic](results/run5_2026-10-05_crossfit/diagnostic/), paper Fig. 6 |
| **Final protocol** (corrected clinician model, final rule, pre-registered)? | **No improvement certifiable.** The clinician model had ignored the previous dose (predicted repeating it 38 % vs 57 % observed); corrected, the guard passes for every candidate, and the most conservative deferral policies are certified to be at most **+0.13 to +0.20 pp** worse than the clinicians — non-inferiority, not improvement | [run 6](results/run6_2026-10-06_final/), [clinician-model study](results/behavior_study/) |
| Does the method work where the truth is known? | Yes (simulator, method validation only): the τ frontier is real; off-policy CIs cover the truth in ≤ 20 % of datasets; the certificate never deployed a worse policy (0 of 27) | [G3](docs/theory/G3_simulator_validation.md), [results](results/simulator/) |
| Are B and C proved? | Yes, in the tabular setting of CQL: B gives the same lower bound with average instead of worst-case pessimism; C concentrates it on far-from-practice doses | [G2](docs/theory/G2_proofs_B_and_C.md) |

**Honest reading.** The contribution is not a policy that beats clinicians but a method that can say
*when* it does: it changes doses only where the data support it, certifies the change on held-out
patients, and otherwise returns current practice. On these data it returns current practice — and it
can say why: the old clinician model's error (≥ 7 % per decision) caused every earlier "certificate"; with it corrected, the honest answer is non-inferiority within 0.2 pp and no certifiable improvement.

Earlier runs, kept for the record (their off-policy estimates use the original clinician model): [run 1](results/run1_2026-10-02/REPORT.md) (first full run),
[run 2](results/run2_2026-10-05/) (same-estimator Δ, ESS flags, τ frontier),
[run 3](results/run3_2026-10-05/REPORT.md) (seed-combined CIs, [decision 0011](docs/decisions/0011-fqe-refit-noise.md)),
[run 4](results/run4_2026-10-05_certified/) (pre-registered certificate). What can and cannot be claimed:
[docs/paper/claims_supported_by_results.md](docs/paper/claims_supported_by_results.md).

## Roadmap to TNNLS — primary goals
1. **G1** Certified deferral as a theorem — done (Theorems 1–2, Corollary 3, guard, validity tests).
2. **G2** Complete proofs for B and C — done (Propositions 2–3, numerical check on 300 MDPs).
3. **G3** One controlled-simulator experiment, labelled method validation only — done (10 datasets).
4. **G4** Use the τ frontier to show where certified improvement is possible — frontier and pre-registered
   certificate and cross-fitted certificates done (no certified improvement; the clinician model is the
   bottleneck).

## Repository structure

```
├── configs/default.yaml           every hyperparameter (follows the blueprint)
├── run_pipeline.py                runs / resumes the pipeline (--check, --smoke, --from)
├── START_PIPELINE.bat             double-click runner (Windows)
├── pipeline/                      s01 download … s11 audits, s12 certificate, s13 simulator, s14–s16 cross-fit,
│                                  s17 clinician model, s18 final protocol, s19–s20 checks, s21–s22 corrected OPE,
│                                  s23 rankings with the corrected clinician model
├── tests/                         CI coverage, certificate validity, tabular propositions
├── src/rlsepsis/
│   ├── data/                      MIMIC-IV and eICU extraction, 4-h windows, preprocessing
│   ├── models/                    GRU encoder, Q-networks, clinician model, coverage
│   ├── algos/                     CQL + A/B/C/D, baselines (BCQ, IQL, SPIBB, AI Clinician, dead-end)
│   ├── eval/                      off-policy evaluation, certificate (Theorems 1–2), safety, TOPSIS / SMAA
│   └── sim/                       sepsis simulator for method validation (G3)
├── docs/
│   ├── blueprint/                 the blueprint PDF + one summary per section (all equations)
│   ├── architecture/              every network and the decision rule
│   ├── system/                    pipeline, training procedure, evaluation workflow, run time
│   ├── data/                      cohort, 47 features, dose bins, rewards, data access rules
│   ├── methods/                   OPE, same-estimator Δ, ESS, TOPSIS, SMAA, concordance, audits
│   ├── literature/                22 related papers, results quoted from their abstracts
│   ├── decisions/                 one file per decision / data-quality fix
│   ├── theory/                    G1 theorem + proofs, G2 proofs for B and C, G3 simulator
│   └── paper/                     TNNLS roadmap, pre-registered analysis plan, G4 results, claims
├── figures/
│   ├── blueprint/                 blueprint figures recreated from their formulas
│   ├── eda/ features/ encoder/    cohort and model figures
│   ├── results/                   evaluation figures (runs 2–4)
│   └── simulator/                 simulator figures (method validation)
├── paper/
│   ├── manuscript/                IEEE TNNLS manuscript: main text (10 pages) and supplement, LaTeX + PDF
│   ├── manuscript_full/           full version, no page limit (32 pages, 24 figures, 26 tables), LaTeX + PDF
│   ├── make_overleaf_zip.py       builds the Overleaf upload of each version
│   └── figures_pub/               publication figures (vector PDF + PNG) and the scripts that make them
└── results/
    ├── cohort/                    Table 1, dose bins, rewards, hospital filter (aggregate)
    ├── run1_2026-10-02/           report, tables, figures, OPE, TOPSIS/SMAA, concordance, audits
    ├── run2_2026-10-05/           same-estimator Δ, ESS flags, τ frontier, subgroup CIs
    ├── run3_2026-10-05/           run 2 with seed-combined (honest) CIs
    ├── run4_2026-10-05_certified/ pre-registered certified deferral (attempts 1–2)
    ├── run5_2026-10-05_crossfit/  cross-fitted certification (Amendments 2–3) and the guard inversion
    ├── run6_2026-10-06_final/     final protocol (confirmatory): corrected clinician model, final rule
    ├── run7_2026-10-06_corrected_ope/ the paper's evaluation: every method with the corrected clinician model
    ├── behavior_study/            which clinician model? (choice by validation log-likelihood)
    ├── simulator/                 simulator experiment (method validation only)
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
