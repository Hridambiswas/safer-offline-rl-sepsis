# 11. Experiments we will report

## Ablation ladder

| Variant | GRU enc. | Ensemble | A | B | C | Dead-end filter |
|---|---|---|---|---|---|---|
| CQL replication (spec) | – | – | – | – | – | – |
| + GRU encoder | ✓ | – | – | – | – | – |
| + ensemble | ✓ | ✓ | – | – | – | – |
| + A | ✓ | ✓ | ✓ | – | – | – |
| + A + B (density) | ✓ | ✓ | ✓ | ✓ | – | – |
| + A + B (ensemble std) | ✓ | ✓ | ✓ | ✓ | – | – |
| + A + B + C | ✓ | ✓ | ✓ | ✓ | ✓ | – |
| Full (blueprint) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Implemented as the method registry in [`pipeline/s07_train_policies.py`](../../pipeline/s07_train_policies.py),
plus "+ A + B (bound-matched)", the final method "+ certified deferral D", and the τ frontier.

## Baselines (Sect. 9.5)
Naive (random, always-max, most-frequent), clinicians (observed), behaviour cloning, Dueling DDQN
(Raghu 2017), AI Clinician (Komorowski 2018, implemented), discrete BCQ, discrete IQL, CQL α = 0.1
(replication), Factored CQL (Tang 2022), SPIBB-DQN (added). Decision Transformer / MeDT were listed as
optional and are not implemented.

## Sensitivity analyses
α₀ ∈ {0.01, 0.1, 1}; λ ∈ {0, 0.25, 0.5, 1}; time step Δt ∈ {1, 2, 4} h; potential weights w; bin
edges (quartile vs fixed). Configured in `sensitivity:`; not yet run.

## Sanity check with known ground truth
The blueprint planned a sepsis simulator where true policy value is computable. **Removed** by the
project rule "real data only" — see [decision 0001](../decisions/0001-real-data-only.md); TNNLS
reviewers are likely to ask for it.
