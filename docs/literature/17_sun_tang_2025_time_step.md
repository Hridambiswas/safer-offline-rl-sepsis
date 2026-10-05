# Sun & Tang 2025 — Exploring Time-Step Size in Reinforcement Learning for Sepsis Treatment

- **Authors:** Y. Sun, S. Tang
- **Venue:** arXiv 2511.20913, 2025
- **Source:** <https://arxiv.org/abs/2511.20913>
- **Data:** sepsis patient data at Δt = 1, 2, 4, 8 h
- **Method:** offline RL pipeline with action re-mapping across time-step sizes

## Reported (from the abstract)
"policies learned at finer time-step sizes (Δt = 1 h and 2 h) using a static behavior policy achieve the overall best performance and stability".

## Gap it leaves
4-h steps are a choice, not a law

## How this project uses or answers it
Δt ∈ {1, 2, 4} h is a planned sensitivity analysis (not yet run).
