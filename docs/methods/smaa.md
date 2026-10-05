# SMAA — robustness of the ranking to the weights

Stochastic Multicriteria Acceptability Analysis (Lahdelma et al. 1998), here applied to TOPSIS: draw
10,000 weight vectors uniformly from the simplex (Dirichlet(1, …, 1)), rank all methods with TOPSIS
under each, and report for every method

- **rank-1 acceptability** — share of weightings under which it ranks first;
- **mean rank** over all weightings.

A method that ranks first only under the authors' chosen weights has low rank-1 acceptability.
Run 1: the clinicians have rank-1 acceptability 0.75 (MIMIC-IV) and 0.75 (eICU); Ours (final) 0.008 and
0.013, with mean ranks 5.3 and 4.1 of 21. Code: `smaa` in
[`src/rlsepsis/eval/safety.py`](../../src/rlsepsis/eval/safety.py).
