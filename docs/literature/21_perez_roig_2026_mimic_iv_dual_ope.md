# Pérez-Roig et al. 2026 — Offline Reinforcement Learning for Hemodynamic Management of Sepsis in the ICU: a MIMIC-IV Study with Dual Off-Policy Evaluation

- **Authors:** M. Pérez-Roig, D. Fernández-Narro, C. Sáez
- **Venue:** arXiv 2608.16482, 2026
- **Source:** <https://arxiv.org/abs/2608.16482>
- **Data:** MIMIC-IV, 36,872 septic ICU stays
- **Method:** 1,000 clustered states, 25 actions (5 × 5), policy iteration; random-forest behaviour policy; WIS and FQE with ESS

## Reported (from the abstract)
ESS 50.1 (vs 4.0 with smoothed counts); learned-policy return 50.8 (WIS) and 46.8 (FQE) vs clinicians 38.2; total variation 0.18.

## Gap it leaves
no CQL, no external validation

## How this project uses or answers it
closest recent comparator: same database and action grid; we add external validation on eICU, conservative deep RL, paired same-estimator comparisons and safety metrics. Their TV 0.18 is directly comparable with our frontier's x-axis.
