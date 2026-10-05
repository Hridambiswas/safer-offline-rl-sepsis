# TOPSIS multi-criteria ranking

No single number captures "best": a method can have a good estimated outcome but rest on 2 patients, or
recommend unseen doses. TOPSIS (Hwang & Yoon 1981) ranks methods by closeness to an ideal solution
across all criteria at once ([`topsis` in `safety.py`](../../src/rlsepsis/eval/safety.py)).

## Steps
1. Decision matrix $X$ (methods × criteria); missing values filled with the criterion mean.
2. Vector normalisation $r_{ij} = x_{ij}/\sqrt{\sum_i x_{ij}^2}$; weights normalised to sum 1;
   $v_{ij} = w_j r_{ij}$.
3. Ideal $A^+$ (best value of each criterion: max for benefit, min for cost) and anti-ideal $A^-$.
4. Distances $d_i^+ = \|v_i - A^+\|_2$, $d_i^- = \|v_i - A^-\|_2$.
5. Closeness $C_i = d_i^-/(d_i^+ + d_i^-)\in[0,1]$; rank by $C_i$ (higher is better).

## Criteria and weights ([`configs/default.yaml`](../../configs/default.yaml))

| Criterion | Weight | Direction | Why |
|---|---|---|---|
| WDR value | 0.20 | benefit | primary outcome estimate |
| FQE value | 0.15 | benefit | model-based outcome estimate |
| WIS value | 0.05 | benefit | least reliable estimator |
| ESS | 0.10 | benefit | how much evidence supports the estimate |
| CVaR₀.₁ | 0.15 | benefit | the worst-off 10 % of patients |
| OOD rate | 0.15 | cost | unseen doses |
| Extreme-dose rate | 0.10 | cost | maximum vasopressor |
| Dead-end rate | 0.10 | cost | likely unrecoverable doses |

Robustness: equal weights; without ESS; SMAA over random weights ([smaa.md](smaa.md)).

## Run 1 result
"Clinicians (observed)" ranks first on all three splits and Ours (final) second; without the ESS
criterion Ours drops to 6th (MIMIC-IV) and 5th (eICU) — its second place is largely bought by staying
close to practice. Tables: [`results/run1_2026-10-02/ranking/`](../../results/run1_2026-10-02/ranking).
