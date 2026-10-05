# Methods foundations

The algorithms and estimators the implementation builds on (cited in the paper; no results quoted).

| Topic | Reference | Used for |
|---|---|---|
| Conservative Q-Learning | A. Kumar, A. Zhou, G. Tucker, S. Levine, NeurIPS 2020 | base learner, Eq. 3; CQL(R) family behind Contribution C; bound behind B |
| Potential-based shaping | A. Y. Ng, D. Harada, S. Russell, ICML 1999 | Proposition 1 (Contribution A) |
| Double Q-learning | H. van Hasselt, A. Guez, D. Silver, AAAI 2016 | all Q-learners |
| Dueling networks | Z. Wang et al., ICML 2016 | dueling and factored heads |
| Q-ensembles for offline RL | G. An, S. Moon, J.-H. Kim, H. O. Song, NeurIPS 2021 | 5-member ensemble, σ_Q |
| Discrete BCQ | S. Fujimoto, E. Conti, M. Ghavamzadeh, J. Pineau, arXiv 1910.01708, 2019 | baseline |
| Implicit Q-learning | I. Kostrikov, A. Nair, S. Levine, ICLR 2022 | baseline |
| SPIBB | R. Laroche, P. Trichelair, R. Tachet des Combes, ICML 2019 | baseline; the safe-improvement guarantee that goal G1 adapts |
| High-confidence policy improvement | P. Thomas, G. Theocharous, M. Ghavamzadeh, ICML 2015 | lower-bound certification idea behind Contribution D |
| Weighted importance sampling | D. Precup, R. S. Sutton, S. Singh, ICML 2000 | WIS, ESS |
| Fitted Q-evaluation | H. M. Le, C. Voloshin, Y. Yue, ICML 2019 | FQE |
| Weighted doubly robust | P. Thomas, E. Brunskill, ICML 2016 | WDR |
| Temperature scaling | C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, ICML 2017 | clinician-model calibration |
| GRU | K. Cho et al., EMNLP 2014 | history encoder |
| Layer normalisation | J. L. Ba, J. R. Kiros, G. E. Hinton, arXiv 1607.06450 | residual MLPs |
| Neural CDEs | P. Kidger, J. Morrill, J. Foster, T. Lyons, NeurIPS 2020 | planned encoder ablation |
| Decision Transformer | L. Chen et al., NeurIPS 2021 | optional baseline (not implemented) |
| TOPSIS | C.-L. Hwang, K. Yoon, 1981 | multi-criteria ranking |
| SMAA | R. Lahdelma, J. Hokkanen, P. Salminen, EJOR 1998 | ranking robustness |
| E-value | T. J. VanderWeele, P. Ding, Ann. Intern. Med. 2017 | concordance analysis |
| Sepsis-3 | M. Singer et al., JAMA 2016 | cohort definition |
| Norepinephrine equivalents | Goradia et al., J. Crit. Care 2021 | vasopressor dose harmonisation |
| d3rlpy | T. Seno, M. Imai, JMLR 2022 | cross-checking |
