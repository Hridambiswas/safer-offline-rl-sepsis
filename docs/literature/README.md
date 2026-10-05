# Literature — sepsis treatment with (offline) reinforcement learning

One file per paper: what it did, what it **reported** (quoted from its own abstract, fetched
2026-10-05 — no number is quoted from memory), the gap it leaves, and how this project uses or answers
it. Methods papers the implementation builds on are listed in
[methods_foundations.md](methods_foundations.md); the side-by-side comparison with our results is in
[comparison_with_our_results.md](comparison_with_our_results.md).

| Paper | Venue | Data | Method |
|---|---|---|---|
| [Raghu et al. 2017](01_raghu_2017_deep_rl_sepsis.md) | Machine Learning for Health workshop, NeurIPS 2017 | MIMIC-III (sepsis cohort) | continuous state-space models and deep reinforcement learning (dueling double DQN) |
| [Komorowski et al. 2018](02_komorowski_2018_ai_clinician.md) | Nature Medicine 24:1716–1720, 2018 | MIMIC-III for development, eICU Research Institute database for external validation | 750 k-means patient states, 25 dose actions (5 × 5 fluids × vasopressors), tabular policy iteration |
| [Gottesman et al. 2019](03_gottesman_2019_guidelines.md) | Nature Medicine 25:16–18, 2019 | — | guidance on evaluating RL from observational health data |
| [Jeter et al. 2019](04_jeter_2019_ai_clinician_critique.md) | arXiv 1902.03271, 2019 | AI Clinician setting | critical re-examination of the AI Clinician |
| [Killian et al. 2020](05_killian_2020_representation_learning.md) | Machine Learning for Health workshop, NeurIPS 2020 | MIMIC-III septic patients | seven history encoders compared for state representation |
| [Liu et al. 2021](06_liu_2021_bias_against_aggressive_treatment.md) | arXiv 2107.04491, 2021 | sepsis ICU data | RL with confidence estimates; subspace learning |
| [Fatemi et al. 2021](07_fatemi_2021_medical_dead_ends.md) | NeurIPS 2021 | septic ICU patients | three networks: state construction, dead-end discovery, confirmation; "treatment security" |
| [Kaushik et al. 2022](08_kaushik_2022_cql_sepsis.md) | arXiv 2203.13884, 2022 | sepsis ICU data | Conservative Q-Learning (CQL) |
| [Tang et al. 2022](09_tang_2022_factored_action_spaces.md) | NeurIPS 2022 | simulators and real-world healthcare datasets | linear Q-function decomposition induced by factored action spaces |
| [Wu et al. 2023](10_wu_2023_wd3qne.md) | npj Digital Medicine 6, 2023 | MIMIC-III (with external validation) | Weighted Dueling Double DQN with embedded human expertise (WD3QNE) |
| [Killian et al. 2023](11_killian_2023_distributional_dead_ends.md) | Transactions on Machine Learning Research, 2023 | toy domain and ICU data | Distributional Dead-end Discovery (DistDeD) |
| [Rahman et al. 2023/2024](12_rahman_2023_medt.md) | NeurIPS workshop 2023 | MIMIC-III | goal-conditioned Medical Decision Transformer (MeDT) |
| [Luo et al. 2024](13_luo_2024_dtr_reexamination.md) | ICML 2024 | a public sepsis dataset | more than 17,000 evaluation experiments |
| [Gao 2025](14_gao_2025_stable_cde.md) | IJCAI 2025 AI4TS workshop | MIMIC-III sepsis cohort | controlled-differential-equation autoencoders with acuity regularisation (SOFA, SAPS-II, OASIS) |
| [Kalimouttou et al. 2025 (OVISS)](15_kalimouttou_2025_oviss_jama.md) | JAMA 2025 | 3,608 Sepsis-3 shock patients, 5 California hospitals (2012–2023); validation 628 + 10,217 patients from 227 US hospitals | RL for vasopressin initiation; weighted importance sampling and IPW pooled logistic regression |
| [Lim et al. 2025](16_lim_2025_more_clear.md) | arXiv 2508.07681, 2025 | MIMIC-III, MIMIC-IV and one private dataset | LLM note embeddings fused with structured data (gated fusion, cross-modal attention) |
| [Sun & Tang 2025](17_sun_tang_2025_time_step.md) | arXiv 2511.20913, 2025 | sepsis patient data at Δt = 1, 2, 4, 8 h | offline RL pipeline with action re-mapping across time-step sizes |
| [Caunhye & Jeewa 2025](18_caunhye_jeewa_2025_dt_vs_offline_rl.md) | SAICSIT 2025 | ANT continuous-control benchmark (not clinical) | DT vs CQL vs IQL |
| [Huang et al. 2025](19_huang_2025_mimic_sepsis_benchmark.md) | arXiv 2510.24500, 2025 | MIMIC-IV, 35,239 ICU patients | curated time-aligned benchmark (vasopressors, fluids, ventilation, antibiotics) |
| [Xu et al. 2026 (medR)](20_xu_2026_medr.md) | arXiv 2602.03305, 2026 | not stated in the abstract | potential functions with three components (survival, confidence, competence), designed with LLM-driven domain knowledge |
| [Pérez-Roig et al. 2026](21_perez_roig_2026_mimic_iv_dual_ope.md) | arXiv 2608.16482, 2026 | MIMIC-IV, 36,872 septic ICU stays | 1,000 clustered states, 25 actions (5 × 5), policy iteration; random-forest behaviour policy; WIS and FQE with ESS |
| [Ren & Liao 2026](22_ren_liao_2026_toxic_mimicry.md) | AMIA 2026 Annual Symposium | MIMIC-III | Counterfactual Clinical Audit: physiological perturbations based on Surviving Sepsis Campaign guidelines |
