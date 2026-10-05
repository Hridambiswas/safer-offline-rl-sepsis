# Kaushik et al. 2022 — A Conservative Q-Learning approach for handling distribution shift in sepsis treatment strategies

- **Authors:** P. Kaushik, S. Kummetha, P. Moodley, R. S. Bapi
- **Venue:** arXiv 2203.13884, 2022
- **Source:** <https://arxiv.org/abs/2203.13884>
- **Data:** sepsis ICU data
- **Method:** Conservative Q-Learning (CQL)

## Reported (from the abstract)
The CQL policy "reaches closer to the physicians policy than conventional deep Q Learning".

## Gap it leaves
one global α; limited evaluation

## How this project uses or answers it
the replicated **CQL α = 0.1** baseline; Contribution B replaces the global α.
