# Raghu et al. 2017 — Deep Reinforcement Learning for Sepsis Treatment

- **Authors:** A. Raghu, M. Komorowski, I. Ahmed, L. Celi, P. Szolovits, M. Ghassemi
- **Venue:** Machine Learning for Health workshop, NeurIPS 2017
- **Source:** <https://arxiv.org/abs/1711.09602>
- **Data:** MIMIC-III (sepsis cohort)
- **Method:** continuous state-space models and deep reinforcement learning (dueling double DQN)

## Reported (from the abstract)
No quantitative result in the abstract; it states the learned policies "could be used to aid intensive care clinicians in medical decision making and improve the likelihood of patient survival".

## Gap it leaves
no protection against actions clinicians never took (overestimation offline)

## How this project uses or answers it
re-implemented as **Dueling DDQN** on identical data; run 1: ESS 3.1, OOD rate 0.34 on MIMIC-IV test — the overestimation problem in practice.
