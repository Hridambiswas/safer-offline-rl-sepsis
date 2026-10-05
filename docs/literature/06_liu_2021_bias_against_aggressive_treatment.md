# Liu et al. 2021 — Offline reinforcement learning with uncertainty for treatment strategies in sepsis

- **Authors:** R. Liu, J. L. Greenstein, J. C. Fackler, J. Bergmann, M. M. Bembea, R. L. Winslow
- **Venue:** arXiv 2107.04491, 2021
- **Source:** <https://arxiv.org/abs/2107.04491>
- **Data:** sepsis ICU data
- **Method:** RL with confidence estimates; subspace learning

## Reported (from the abstract)
RL "is biased against aggressive intervention due to the confounding relationship between mortality and level of treatment received".

## Gap it leaves
confounding by severity

## How this project uses or answers it
severity-adjusted discordance (Eq. 21), IPTW concordance; our FQE ranks the naive "most frequent dose" above clinicians on MIMIC-IV (run 1, −3.6 pp) — the same artefact.
