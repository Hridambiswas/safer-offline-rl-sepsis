# Research strategy — Safer Offline RL for Sepsis Dosing

*Prepared 3 October 2026, before the first real-data training run.*

## 1. Verdict

- **Training is worth doing.** It is the experiment itself: about 4–5 hours of compute on data that
  is now fully downloaded (MIMIC-IV v3.1 and eICU-CRD v2.0, 29 tables).
- **Not as currently built.** A review of the pipeline found four problems that would undermine
  any claim a reviewer checks (Section 5.1). They take about 2 hours to fix.
- **"Easily beat any top-journal paper" cannot be promised honestly.** Off-policy results in
  sepsis RL are scrutinised heavily (Jeter 2019, Gottesman 2019, Luo 2024). What *can* be built
  is a study that **exceeds the best existing paper on rigour, scope and safety evidence**, and
  reports the outcome honestly whichever way it falls.

## 2. The bar: what the best existing work did

| Work | Venue | Data | Method | How it was validated | What it lacks |
|---|---|---|---|---|---|
| **OVISS** (Kalimouttou et al.) | **JAMA 2025** | Train UCSF; external MIMIC-IV, eICU, UPMC (14,453 patients, 232 hospitals) | Tree-based batch RL; **binary** vasopressin start | WIS; IPTW pooled logistic regression on concordant epochs (aOR 0.81, 95 % CI 0.73–0.91); E-value 1.46; falsification tests | One yes/no decision, no dosing, no safety constraints, no OOD control |
| Pérez-Roig et al. | arXiv 2026 | MIMIC-IV, 36,872 stays | Tabular policy iteration, 25 actions | WIS + FQE, ESS 50 | No CQL, single centre, no external validation |
| MORE-CLEAR (Lim et al.) | npj Digit. Med. 2026 | MIMIC-III/IV + SNUH | LLM note embeddings + CQL | WIS / FQE | Needs clinical notes (eICU has none); no safety analysis |
| Kaushik et al. | arXiv 2022 | MIMIC-III | Plain CQL | Limited | One global α |
| Tang et al. | NeurIPS 2022 | MIMIC-III | Factored Q-function | WIS | Dose bins treated as unordered |
| Fatemi et al. | NeurIPS 2021 | MIMIC-III | Dead-end networks | — | Safety signal only, no policy |
| Toxic-mimicry audits | AMIA 2025 | MIMIC-III | Guideline-anchored counterfactual audits | — | Shows standard OPE misses unsafe behaviour |
| **ACL-QL** (Wu et al.) | **IEEE TNNLS 2024** | D4RL | Learned per-transition conservatism | — | **Closest prior art to Contribution B** |
| **SPIBB** (Laroche et al.) | ICML 2019 | — | Follow the baseline where data are scarce | — | Closest prior art to "safe improvement" |

**Gap no one has filled:** *dosing* of fluids and vasopressors (not a single binary decision),
with an explicit, provable notion of where the data support a change, validated on independent
multi-hospital data with OVISS-level clinical evidence and guideline audits.

## 3. Honest novelty check of the blueprint's contributions

| | Contribution | Prior art found | How to position it |
|---|---|---|---|
| **A** | Potential-based reward | Theory from 1999 (Ng et al.) | Present as a **diagnosis and fix**, not new theory. New finding to show: the standard Eq. 1 reward **mechanically penalises starting vasopressors**, because cardiovascular SOFA counts vasopressor use. This gives a mechanism for the documented "RL avoids aggressive treatment" bias (Liu 2021). |
| **B** | Coverage-adaptive α(s) | ACL-QL (TNNLS 2024), count-based pessimism (2023), ensemble penalties (2021–22) | **Must reposition.** Make it closed-form from the CQL bound, *action-aware* (n(s,a) ≈ n̂(s)·π̂_b(a\|s)), with a pointwise minimal-pessimism guarantee (Prop. 2) and no extra learned networks. Compare against SPIBB. |
| **C** | Dose-distance-aware penalty | None found | Strongest methodological novelty; keep as is. |
| **D** *(new)* | Coverage-aware deferral with certified improvement | HCOPE (Thomas 2015), SPIBB, abstention (2025) | Change a dose only where the improvement is certified; otherwise follow the clinician. Report the share of decisions changed against estimated mortality. |

## 4. What a defensible, high-impact result looks like

**These are targets to pre-register before training, not results.**

| Endpoint | Target |
|---|---|
| **Primary: certified improvement** | Paired Δ estimated mortality (ours − clinicians), WDR with γ = 1: 95 % upper bound < 0 on **MIMIC-IV test and eICU** |
| Trustworthiness | ESS ≥ 5 % of test patients, at least 10× that of prior RL methods |
| Safety | OOD recommendations < 2 %; extreme-vasopressor rate ≤ clinicians; fewer dead-end recommendations than every baseline |
| Clinical audits | ≥ 90 % pass rate on guideline-anchored perturbations (lactate ↑, MAP ↓, fluid overload) |
| OVISS-style concordance | Adjusted OR of death for concordant epochs < 1 with CI excluding 1; E-value reported; falsification test null |
| Consistency | Same direction across eICU hospitals, sex, age, septic shock, SOFA tertiles, heart failure / end-stage renal disease |

**Draft headline if the targets are met:** *"Across two databases and 209 hospitals, a dose- and
coverage-aware conservative RL policy achieved a certified improvement over clinician practice
while changing only the decisions the data supported, with near-zero out-of-distribution
recommendations; prior RL policies either could not be certified or relied on unsupported
doses."*

**Realistic scenarios** (all publishable if the evaluation is rigorous):
- **Best:** all targets met. Strong paper at npj Digital Medicine, IEEE J-BHI or TNNLS level.
- **Likely:** ours clearly safest and most trustworthy, with improvement over clinicians on FQE
  and WDR but CIs touching 0 on one dataset. Still a strong J-BHI-level paper.
- **Worst:** no method is certifiably better than clinicians. A rigorous negative and benchmark
  result in the style of Luo 2024; contributions shown to cut unsafe recommendations.

## 5. Architecture changes

```mermaid
flowchart LR
  M[MIMIC-IV v3.1] --> C[Sepsis-3 cohort<br/>4-h steps]
  E[eICU-CRD v2.0<br/>quality-filtered hospitals] --> C
  C --> F[47 features + masks + time-since<br/>+ previous doses]
  F --> G[GRU history encoder<br/>pretrained, frozen]
  G --> Q[Q-ensemble M=5<br/>factored dueling head<br/>CQL + A + B' + C]
  G --> B[Clinician model π̂b]
  G --> D[Dead-end network Q_D]
  Q --> P[Behaviour-anchored policy<br/>π ∝ π̂b · exp((Q̄ − κσ)/τ)]
  B --> P
  D -->|mask unsafe doses| P
  P --> R[Coverage-aware deferral D<br/>change only certified decisions]
  R --> V[Evaluation: Δ mortality + ESS, safety,<br/>OVISS concordance + E-value,<br/>guideline audits, subgroups, TOPSIS + SMAA]
```

### 5.1 Must fix before training (correctness)

| # | Problem found in the current code | Fix | Why it matters |
|---|---|---|---|
| A1 | Cardiovascular SOFA in the state uses the vasopressor given in the **same** window. The clinician's action leaks into the state. | Use the previous window's vasopressor dose | Reviewers check for leakage; it also inflates behaviour cloning |
| A2 | Vasopressor doses in mcg/min with missing weight become NaN and silently count as "no vasopressor" | Fall back to sex-specific median weight; report conversion coverage | Wrong actions bias everything downstream |
| A3 | eICU fluid charting is sparse (17 % of steps vs 81 % in MIMIC in early checks), so the external test confuses charting with practice | Keep eICU hospitals with adequate intake and infusion documentation; report filtered and unfiltered results | External validation must test practice, not charting habits |
| A4 | The history encoder sees no past actions (a POMDP history should include them) | Add previous fluid and vasopressor doses to the encoder input | Better π̂_b and Q; "on vasopressors now" is key clinical state |
| A5 | ε-greedy deterministic policies make importance weights collapse (ESS near 0), so WIS and WDR are near-meaningless | Behaviour-anchored stochastic policy for our method (closed-form solution of KL-regularised CQL); baselines kept as published; ESS reported for all | Without this no OPE number is credible |
| A6 | Results are in "return units" and model selection uses the FQE mean | Report estimated mortality (γ = 1) with **paired** differences vs clinicians; select on validation lower confidence bound | Clinicians read mortality; pessimistic selection avoids winner's curse |

### 5.2 Novelty upgrades

| # | Change | Effort |
|---|---|---|
| B1 | **B made bound-matched:** α(s) = clip(ε̂(s) / D̂_CQL(s)), with n(s,a) ≈ n̂(s)·π̂_b(a\|s) and the current policy; density-only and ensemble-std kept as ablations | ~1 h |
| B2 | **D, coverage-aware deferral:** recommend a different dose only where the ensemble lower-bound advantage is positive and coverage is adequate; certification curves | ~1.5 h |
| B3 | **SPIBB-DQN baseline**, the closest "safe improvement" competitor | ~1 h |
| B4 | Report each method's mean dose distance from the clinician (supports C) | minutes |

### 5.3 Evaluation upgrades (top-journal clinical evidence)

| # | Change | Effort |
|---|---|---|
| C1 | **OVISS-style concordance:** epoch-level pooled logistic regression with IPTW for time-varying confounders, hospital fixed effects (eICU), **E-values**, **falsification test** (negative-control outcome); run for ours and each prior method | ~2 h |
| C2 | **Guideline-anchored counterfactual audits** on real test states (lactate ↑, MAP ↓, fluid overload ↑, FiO₂ ↑); pass rates per method | ~1.5 h |
| C3 | **Subgroups:** sex, age, race, septic shock, SOFA tertiles, HF/ESRD; per-hospital results in eICU | ~1 h |
| C4 | **Mechanism figure for A:** vasopressor use by policies trained on Eq. 1 vs Eq. 5 | ~0.5 h |
| C5 | **TOPSIS + SMAA:** rank acceptability across 10,000 random weightings, against cherry-picking criticism | ~0.5 h |

### 5.4 Optional, for a top-of-top version

- **Third database for international validation:** HiRID or SICdb (both on PhysioNet).
  Feasibility of infection markers and dosing data to be checked first; adds 2–3 days.
- Decision Transformer / MeDT baseline (optional in the blueprint).
- Sensitivity analyses: Δt = 1/2/4 h, α₀, λ, bin edges, reward weights.
- ACL-QL as a baseline (complex; may be requested by TNNLS reviewers).

## 6. Folder restructure

- **Remove:** `src/rlsepsis/sim/` (simulator excluded), `data/raw/*-demo/` and the demo code path.
  Replace with a `--smoke` mode that crash-tests on a small random subset of the *real* data.
- **Add:** `paper/` (auto-generated manuscript tables and figures, so every number in the paper
  comes from result files, blueprint Sect. 12), `docs/` (this strategy and data decisions), and a
  `.gitignore` that **never** lets credentialed data or models leave the machine (DUA).

## 7. Plan

1. Restructure folders and apply fixes A1–A6 (~2 h).
2. Run s02–s06 on the full data (~1–1.5 h); meanwhile implement B1–B3.
3. Train all methods with 5 seeds (~4–5 h); meanwhile implement C1–C5 (no retraining needed).
4. Evaluate and generate the report (~1 h). Results next morning.

## 8. Risks to manage

- **OPE unreliability** (Luo 2024): addressed by several estimators, ESS, concordance with
  E-values, audits and subgroup consistency, not by one number.
- **Overclaiming:** use certified lower bounds and paired differences; state all limitations
  (blueprint Sect. 14).
- **Data use agreement:** the credentialing application states data stay on a *personal secured
  computer*. Confirm with Prof. Bandyopadhyay that this lab PC qualifies.

## Sources

- OVISS, JAMA 2025: https://pmc.ncbi.nlm.nih.gov/articles/PMC11920879/
- Pérez-Roig et al. 2026: https://arxiv.org/abs/2608.16482
- MORE-CLEAR, npj Digital Medicine 2026: https://www.nature.com/articles/s41746-026-02611-8
- ACL-QL, IEEE TNNLS: https://arxiv.org/abs/2412.16848
- Count-based conservatism: https://arxiv.org/abs/2307.11352
- SPIBB, ICML 2019: http://proceedings.mlr.press/v97/laroche19a/laroche19a.pdf
- High-confidence policy improvement (Thomas 2015): https://people.cs.umass.edu/~pthomas/papers/Thomas2015b.pdf
- Offline guarded safe RL (2025): https://arxiv.org/abs/2505.16242
- Toxic mimicry / counterfactual clinical audits (AMIA): https://amia.secure-platform.com/symposium/gallery/rounds/82037/details/30348
- Kaushik et al. CQL for sepsis: https://arxiv.org/pdf/2203.13884
