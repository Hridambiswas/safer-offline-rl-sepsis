# Baseline architectures

All baselines are re-implemented and trained on the identical cohort, features, actions and splits
(numbers are never copied from papers).

| Baseline | State | Architecture / algorithm | Key settings |
|---|---|---|---|
| Random, Always max dose, Most frequent dose | — | fixed rules | sanity floor for OPE (Luo et al. 2024) |
| Clinicians (observed) | — | the calibrated clinician model π̂_b | reference |
| Behaviour cloning | z | argmax π̂_b | "copy the doctors" |
| Dueling DDQN (Raghu 2017) | 47 features | dueling residual MLP, double DQN, no conservatism | original reward |
| AI Clinician (Komorowski 2018) | 47 features | MiniBatch k-means (750 clusters) + empirical transition model + policy iteration (γ = 0.99); actions seen < 5 times in a cluster disallowed | absorbing survive/die states ±15 |
| CQL α = 0.1 (Kaushik 2022; replication spec) | 47 features | plain 25-output residual MLP + CQL | α = 0.1 |
| Factored CQL (Tang 2022) | 47 features | factored head without interaction + CQL | α = 0.1 |
| Discrete BCQ (Fujimoto 2019) | z | Q-network + generative model; actions with π̂(a)/max π̂ < 0.3 excluded | threshold 0.3 |
| Discrete IQL (Kostrikov 2022) | z | expectile value regression + advantage-weighted policy extraction | expectile 0.7, temperature 3 |
| SPIBB-DQN (Laroche 2019) | z | Q-learning with bootstrapping to π̂_b where $\hat n(s,a) < n_\wedge$ | $n_\wedge$ = 25 % quantile of training $\hat n(s,a)$ |

Implementation: [`src/rlsepsis/algos/baselines.py`](../../src/rlsepsis/algos/baselines.py);
registry in [`pipeline/s07_train_policies.py`](../../pipeline/s07_train_policies.py).
