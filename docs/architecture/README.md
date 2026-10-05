# Model architecture

The system is a team of small neural networks, each with one job (blueprint Sect. 9, Fig. 5):
(1) a **memory** network that reads the patient's last hours and summarises them; (2) five **dosing**
networks that each score all 25 doses — when they disagree, we are unsure; (3) a **doctor-imitation**
network, used only to grade the AI fairly; (4) a **danger** network that blocks doses likely to lead
to an unrecoverable state; plus (5) a **coverage** estimator and (6) the **decision rule** that turns
scores into a recommendation.

```mermaid
flowchart TB
    IN["Input every 4 h<br/>47 features + missing-value masks<br/>+ time since last measurement<br/>+ previous 4-h doses"] --> ENC
    ENC["① GRU history encoder → z_t ∈ R^64<br/>pre-trained: next observation, SOFA, death<br/>then FROZEN"]
    ENC --> QE["② Q-ensemble (M = 5)<br/>residual MLP 3×256 + LayerNorm<br/>factored dueling head Q = V + A_fluid + A_vaso + A_int<br/>trained with CQL + A + B + C"]
    ENC --> BM["③ Clinician model π̂_b(a|s)<br/>MLP classifier on z_t, temperature-calibrated"]
    ENC --> DE["④ Dead-end network Q_D(s,a) ∈ [−1, 0]<br/>reward −1 at death, γ = 1"]
    ENC --> COV["⑤ Coverage n̂(s)<br/>k-NN count in z-space (leave-own-stay-out)"]
    COV -- "α(s) (Contribution B)" --> QE
    BM -- "π̂_b (bound-matched α)" --> QE
    QE -- "Q̄, σ_Q" --> DR
    DE -- "safe set A_safe = {a : Q_D > −δ}" --> DR
    BM -- "anchor π̂_b" --> DR
    COV -- "n̂(s) ≥ n_min" --> DR
    DR["⑥ Decision rule (Eq. 15 + Contribution D)<br/>π(a|s) ∝ π̂_b(a|s) exp(S(s,a)/τ) on A_safe<br/>defer to clinician unless covered and certified"] --> OUT["Recommended dose (one of 25)"]
    BM -. "evaluation only" .-> EV["⑦ Evaluation: FQE network, WIS / WDR with π̂_b,<br/>bootstrap CIs, safety metrics"]
```

| # | Component | Document | Code |
|---|---|---|---|
| ① | GRU history encoder | [01_gru_history_encoder.md](01_gru_history_encoder.md) | [`models/encoder.py`](../../src/rlsepsis/models/encoder.py) |
| ② | Q-ensemble, factored dueling head | [02_q_ensemble_factored_dueling.md](02_q_ensemble_factored_dueling.md) | [`models/networks.py`](../../src/rlsepsis/models/networks.py), [`algos/q_learning.py`](../../src/rlsepsis/algos/q_learning.py) |
| ③ | Clinician (behaviour) model | [03_clinician_behaviour_model.md](03_clinician_behaviour_model.md) | [`models/behavior.py`](../../src/rlsepsis/models/behavior.py) |
| ④ | Dead-end network | [04_dead_end_network.md](04_dead_end_network.md) | [`algos/baselines.py`](../../src/rlsepsis/algos/baselines.py) |
| ⑤ | Coverage estimator | [05_coverage_estimator.md](05_coverage_estimator.md) | [`models/coverage.py`](../../src/rlsepsis/models/coverage.py) |
| ⑥ | Decision rule and certified deferral | [06_decision_rule_and_certified_deferral.md](06_decision_rule_and_certified_deferral.md) | `greedy_actions`, `anchored_policy` |
| ⑦ | FQE evaluation network | [07_fqe_evaluation_network.md](07_fqe_evaluation_network.md) | [`eval/ope.py`](../../src/rlsepsis/eval/ope.py) |
| — | Baseline architectures | [08_baseline_architectures.md](08_baseline_architectures.md) | [`algos/baselines.py`](../../src/rlsepsis/algos/baselines.py) |
| — | All hyperparameters | [09_hyperparameters.md](09_hyperparameters.md) | [`configs/default.yaml`](../../configs/default.yaml) |

## Choices deliberately not made (blueprint Sect. 9.6)
- **LLM reading of clinical notes** (MORE-CLEAR): eICU has no notes, so external validation would break.
- **Continuous-dose actor–critic** (TD3+BC, SAC): incompatible with the 25-dose design and Contribution C.
- **Transformer encoder:** stays have at most 18 steps; a GRU is sufficient and cheaper.
- **Decision Transformer as main method:** contributions A–C are defined on Q-functions.
