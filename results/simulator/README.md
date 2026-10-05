# Simulator experiment (G3) — method validation only

**Simulated patients, not clinical evidence.** Ten independent datasets from the controlled sepsis
simulator ([`src/rlsepsis/sim/sepsis_sim.py`](../../src/rlsepsis/sim/sepsis_sim.py)), run by
[`pipeline/s13_simulator.py`](../../pipeline/s13_simulator.py). Because every policy can be rolled out on
fresh simulated patients, its true mortality is known and the estimators and the certificate are checked
against the truth. Write-up: [`docs/theory/G3_simulator_validation.md`](../../docs/theory/G3_simulator_validation.md).

| File | Content |
|---|---|
| `summary.md` | all tables of the experiment |
| `methods.csv` | per dataset × policy: true Δ mortality, WIS / FQE / WDR estimates with CIs, coverage, ESS |
| `frontier.csv` | D at fixed τ: truth vs estimate |
| `certificates.csv` | the registered protocol (Amendment-1 deferral, η = 0.05) per dataset × certification size |
| `certificate_grid.csv` | every certificate: family × η × certification size × dataset, bound vs truth |
| `certificate_grid_summary.csv` | power, validity (certified but truly worse), bound overclaims, A2 guard |

Figures: [`figures/simulator/`](../../figures/simulator/) and paper Fig. 3
([`paper/figures_pub/fig3_simulator.pdf`](../../paper/figures_pub/fig3_simulator.pdf)).
