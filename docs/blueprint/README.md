# Project blueprint

The planning document for the paper, **"Safer Offline Reinforcement Learning for Sepsis Dosing —
Project Blueprint: what we are doing, why, and the mathematics behind each part"** (Group 3, Sepsis
Treatment Optimization, September 2026; target IEEE TNNLS / IEEE J-BHI): [`Safer_Offline_RL_for_Sepsis_Dosing_Blueprint.pdf`](Safer_Offline_RL_for_Sepsis_Dosing_Blueprint.pdf).

Each section of the PDF is summarised below, with the equations, the plain-language explanation and
what the implementation does with it.

| # | Section | File |
|---|---|---|
| 1 | The project in one page | [01_project_in_one_page.md](01_project_in_one_page.md) |
| 2 | Related work: where we stand | [02_related_work.md](02_related_work.md) |
| 3 | Data | [03_data.md](03_data.md) |
| 4.1 | The decision problem as a Markov Decision Process | [04_mdp_formulation.md](04_mdp_formulation.md) |
| 4.2 | Why ordinary deep Q-learning fails offline | [05_why_dqn_fails_offline.md](05_why_dqn_fails_offline.md) |
| 4.3 | Conservative Q-Learning (replication) | [06_conservative_q_learning.md](06_conservative_q_learning.md) |
| 5 | Contribution A — policy-invariant reward | [07_contribution_A_policy_invariant_reward.md](07_contribution_A_policy_invariant_reward.md) |
| 6 | Contribution B — coverage-adaptive conservatism α(s) | [08_contribution_B_coverage_adaptive_alpha.md](08_contribution_B_coverage_adaptive_alpha.md) |
| 7 | Contribution C — dose-distance-aware conservatism | [09_contribution_C_dose_distance_penalty.md](09_contribution_C_dose_distance_penalty.md) |
| 8 | The full proposed method | [10_full_objective.md](10_full_objective.md) |
| 9 | Model architecture | [../architecture/README.md](../architecture/README.md) |
| 10.1 | Off-policy evaluation | [11_off_policy_evaluation.md](11_off_policy_evaluation.md) |
| 10.2–10.4 | Safety, discordance, external validation | [12_safety_discordance_external.md](12_safety_discordance_external.md) |
| 11 | Experiments we will report | [13_experiments.md](13_experiments.md) |
| 12–14 | Tools, roadmap, honest limitations | [14_tools_roadmap_limitations.md](14_tools_roadmap_limitations.md) |
| — | What changed between the blueprint and the implementation | [15_blueprint_vs_implementation.md](15_blueprint_vs_implementation.md) |

The blueprint's figures are recreated in [`figures/blueprint/`](../../figures/blueprint) (computed
plots, from their formulas) and as diagrams in [`docs/system/`](../system) and
[`docs/architecture/`](../architecture).
