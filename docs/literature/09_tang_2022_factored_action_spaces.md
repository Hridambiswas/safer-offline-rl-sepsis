# Tang et al. 2022 — Leveraging Factored Action Spaces for Efficient Offline Reinforcement Learning in Healthcare

- **Authors:** S. Tang, M. Makar, M. W. Sjoding, F. Doshi-Velez, J. Wiens
- **Venue:** NeurIPS 2022
- **Source:** <https://arxiv.org/abs/2305.01738>
- **Data:** simulators and real-world healthcare datasets
- **Method:** linear Q-function decomposition induced by factored action spaces

## Reported (from the abstract)
Zero bias under stated conditions; otherwise "better sample efficiency without necessarily sacrificing policy optimality" and "a better bias-variance trade-off".

## Gap it leaves
treats dose bins as unordered

## How this project uses or answers it
**Factored CQL** baseline and our factored head with an interaction term; Contribution C adds the order of the bins.
