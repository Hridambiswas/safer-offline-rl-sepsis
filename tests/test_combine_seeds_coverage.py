"""
Coverage check for combine_seeds() (decision 0011): does the 95 % interval contain the true Δ = 0
about 95 % of the time when FQE re-fits add noise between seeds?

Model: Δ_k = θ + u + e_k,  u ~ N(0, σ_u²) patient sampling shared by all seeds (paired resamples),
       e_k ~ N(0, σ_e²) re-fit / training noise, independent between seeds; θ = 0.

The old interval (mean of the per-seed bootstrap percentiles) ignores e_k and under-covers when
σ_e is large; the combined interval should stay near 95 %.

    python tests/test_combine_seeds_coverage.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.eval.ope import combine_seeds  # noqa: E402


def coverage(sigma_u, sigma_e, k=5, n_boot=500, n_sim=1000, seed=1):
    rng = np.random.default_rng(seed)
    new = old = 0
    for i in range(n_sim):
        u = rng.normal(0, sigma_u)
        points = u + rng.normal(0, sigma_e, k)
        replicates = points[:, None] + rng.normal(0, sigma_u, n_boot)[None, :]   # paired
        c = combine_seeds(points, replicates, n_draws=4000, seed=i)
        new += c["lo"] <= 0 <= c["hi"]
        lo = np.mean(np.percentile(replicates, 2.5, axis=1))
        hi = np.mean(np.percentile(replicates, 97.5, axis=1))
        old += lo <= 0 <= hi
    return new / n_sim, old / n_sim


def main():
    print("σ_patient  σ_refit   coverage(combined)  coverage(old: mean of per-seed CIs)")
    worst = 1.0
    for su, se in [(0.3, 0.0), (0.3, 0.3), (0.3, 0.6), (0.2, 0.8)]:
        c_new, c_old = coverage(su, se)
        worst = min(worst, c_new)
        print(f"   {su:4.1f}      {se:4.1f}        {c_new:.3f}               {c_old:.3f}")
    assert worst >= 0.93, f"combined interval under-covers ({worst:.3f})"
    print("✓ combined interval keeps ~95 % coverage")


if __name__ == "__main__":
    main()
