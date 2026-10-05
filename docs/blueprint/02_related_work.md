# 2. Related work: where we stand

Many groups have tried AI for sepsis dosing since 2017; a simple copy would not be new. The blueprint
positions the project against these works (full notes per paper, with the results quoted from the
papers' abstracts, are in [docs/literature](../literature)):

| Work | What it did | Gap we use |
|---|---|---|
| Raghu et al. 2017 | Deep Q-networks for sepsis (MIMIC-III) | No protection against unseen actions |
| Komorowski et al. 2018 (Nature Medicine) | "AI Clinician": 750 clustered states, 25 actions | Crude states; criticised as fragile |
| Jeter et al. 2019; Gottesman et al. 2019 | Sensitivity to discretisation, OPE artefacts, risky rare actions | Any new work must answer these |
| Fatemi et al. 2021 (NeurIPS) | Medical dead-ends (unrecoverable states) | Reused as a safety metric / filter |
| Liu et al. 2021 | RL biased against aggressive treatment (confounding by severity) | Motivates the severity-adjusted analysis |
| Kaushik et al. 2022 | Plain CQL for sepsis | One global α; limited evaluation |
| Tang et al. 2022 (NeurIPS) | Factored fluid/vasopressor Q-function | Treats dose bins as unordered |
| Sun & Tang 2025 | 1 h / 2 h time steps beat 4 h | Ablation for us |
| Pérez-Roig et al. 2026 | MIMIC-IV, 25 actions, WIS + FQE with ESS | No CQL, no external validation |

Evidence used for the architecture (blueprint Sect. 9.1): Killian et al. 2020 (sequential history
encoders), Gao 2025 (stable CDE encoders, acuity alignment), Luo et al. 2024 (ICML; rankings flip
with OPE metric and MDP design, naive baselines sometimes win), An et al. 2021 (Q-ensembles),
Rahman et al. 2023 and Caunhye & Jeewa 2025 (decision transformers), Lim et al. 2025 (LLM note
embeddings — not used, eICU has no notes).
