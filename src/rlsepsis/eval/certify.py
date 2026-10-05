"""
High-confidence certification of a policy's improvement over the clinicians (goal G1).

Contribution D proposes a policy π_D that equals the clinicians' policy π_b on deferred states and
moves probability elsewhere only on certified ones. Whether π_D may be deployed is decided by a
finite-sample lower bound on V(π_D) − V(π_b), computed on held-out data (Theorem 1,
docs/theory/G1_certified_deferral_theorem.md):

  returns G ∈ [g_min, g_max]; shifted G' = G − g_min ≥ 0
  importance weight of trajectory i:  w_i = Π_t π_D(a_t|s_t) / π_b(a_t|s_t)   (= 1 on deferred steps)
  X_i = (min(w_i, c) − 1) · G'_i ∈ [−(g_max − g_min), (c − 1)(g_max − g_min)]
  E[X_i] ≤ E[(w_i − 1) G'_i] = V(π_D) − V(π_b)         (truncation lowers non-negative terms)
  a valid one-sided (1 − δ) lower confidence bound for E[X]: betting (Waudby-Smith & Ramdas 2024,
  default; adapts to the low variance of mostly-deferred trajectories) or empirical Bernstein
  (Maurer & Pontil 2009, Thm 4; pays a fixed range term and is far more conservative)

Procedure (select_and_certify): candidates and the truncation level c are chosen on one half of the
validation trajectories (A); the single chosen candidate is certified on the other half (B) at
level δ. If its bound is ≥ 0 the candidate is deployed, otherwise the clinicians' policy is
(deferral everywhere). Then P(V(deployed) < V(π_b)) ≤ δ.
"""

import numpy as np

from .ope import importance_ratios, returns


def trajectory_weights(pi_e, pi_b, d):
    """w_i = Π_t π_e(a_t|s_t) / π_b(a_t|s_t) over the valid steps of trajectory i (float64)."""
    rho = importance_ratios(pi_e, pi_b, d)
    return rho[np.arange(rho.shape[0]), d["length"] - 1]


def empirical_bernstein_lb(x, a, b, delta):
    """One-sided (1 − δ) lower bound on E[X] for i.i.d. X ∈ [a, b] (Maurer & Pontil 2009, Thm 4)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return -np.inf
    log_term = np.log(2.0 / delta)
    var = x.var(ddof=1)
    return float(x.mean() - np.sqrt(2.0 * var * log_term / n)
                 - 7.0 * (b - a) * log_term / (3.0 * (n - 1)))


def betting_lb(x, a, b, delta, seed=0, c=0.5, iters=40):
    """
    One-sided (1 − δ) lower bound on E[X] for i.i.d. X ∈ [a, b] by betting
    (Waudby-Smith & Ramdas 2024, JRSSB; predictable plug-in bets, fixed-n tuning).

    Y = (X − a)/(b − a) ∈ [0, 1]. For a candidate mean m, the capital
        K(m) = Π_i (1 + λ_i(m) (Y_i − m)),   λ_i(m) = min( sqrt(2 log(1/δ) / (n σ̂²_{i−1})), c/m )
    is a non-negative supermartingale when E[Y] ≤ m, so by Ville's inequality
    P(K(m) ≥ 1/δ) ≤ δ: every m with K(m) ≥ 1/δ is rejected. K is non-increasing in m, so the
    bound is found by bisection. Valid for any sample size; much tighter than empirical
    Bernstein when most X are near 0 (deferred trajectories).
    """
    y = (np.asarray(x, float) - a) / (b - a)
    n = len(y)
    if n < 2:
        return -np.inf
    y = np.random.default_rng(seed).permutation(y)
    i = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(y)) / (i + 1)
    sig2 = (0.25 + np.cumsum((y - mu) ** 2)) / (i + 1)
    sig2_prev = np.concatenate([[0.25], sig2[:-1]])              # predictable
    lam_tilde = np.sqrt(2.0 * np.log(1.0 / delta) / (n * sig2_prev))
    log_thresh = np.log(1.0 / delta)

    def log_capital(m):
        lam = np.minimum(lam_tilde, c / max(m, 1e-12))
        return np.log1p(lam * (y - m)).sum()

    lo, hi = 0.0, 1.0
    if log_capital(lo + 1e-12) < log_thresh:                      # nothing can be rejected
        return float(a)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if log_capital(mid) >= log_thresh:
            lo = mid                                              # mean > mid with conf. 1 − δ
        else:
            hi = mid
    return float(a + lo * (b - a))


def improvement_lb(w, G, c, delta, g_min=-15.0, g_max=15.0, method="betting"):
    """
    (1 − δ) lower bound on V(π_e) − V(π_b) from trajectories with weights w and returns G,
    truncating the weights at c ≥ 1. Returns (lower bound, point estimate of the truncated mean).
    method: "betting" (default, Waudby-Smith & Ramdas 2024) or "bernstein" (Maurer & Pontil 2009).
    """
    span = g_max - g_min
    gp = np.asarray(G, float) - g_min
    x = (np.minimum(np.asarray(w, float), c) - 1.0) * gp
    lo, hi = -span, (c - 1.0) * span
    bound = (betting_lb(x, lo, hi, delta) if method == "betting"
             else empirical_bernstein_lb(x, lo, hi, delta))
    return bound, float(x.mean())


def split_halves(n, seed=2026):
    """Fixed random split of n held-out trajectories into selection (A) and certification (B)."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def select_and_certify_weights(weights, G, delta=0.05, c_grid=(1.5, 2, 3, 5, 10, 20, 50),
                               split_seed=2026, g_min=-15.0, g_max=15.0, method="betting"):
    """
    weights: {candidate name: per-trajectory importance weight w_i (N,)} on the held-out split,
    G: returns (N,). Selection on half A (lower bound maximised over candidates × c, each at level
    δ, for ranking only); the chosen (candidate, c) is certified ONCE on half B at level δ.
    The half-B bound of every other candidate is reported for description only.
    """
    A, B = split_halves(len(G), split_seed)
    table, best = {}, None
    for name, w in weights.items():
        row = {"ess_full": float(w.sum() ** 2 / max((w ** 2).sum(), 1e-300)),
               "max_w": float(w.max()), "share_w_ne_1": float(np.mean(np.abs(w - 1) > 1e-9))}
        lbA = {c: improvement_lb(w[A], G[A], c, delta, g_min, g_max, method)[0] for c in c_grid}
        c_star = max(lbA, key=lbA.get)
        lbB, meanB = improvement_lb(w[B], G[B], c_star, delta, g_min, g_max, method)
        row.update({"lb_A": lbA[c_star], "c_A": c_star, "lb_B": lbB, "mean_trunc_B": meanB})
        table[name] = row
        if best is None or row["lb_A"] > table[best]["lb_A"]:
            best = name
    lb_cert = table[best]["lb_B"]
    # value V = 15 (1 − 2 p): a lower bound L on ΔV is an upper bound −L/30 on the mortality change
    return {"selected": best, "c": table[best]["c_A"], "lb_value": lb_cert,
            "mortality_change_ub_pp": -100.0 * lb_cert / (g_max - g_min),
            "certified": bool(lb_cert >= 0.0), "delta": delta, "method": method,
            "n_A": int(len(A)), "n_B": int(len(B)), "table": table}


def select_and_certify(candidates, d, pi_b, delta=0.05, c_grid=(1.5, 2, 3, 5, 10, 20, 50),
                       gamma=1.0, split_seed=2026, g_min=-15.0, g_max=15.0, method="betting"):
    """candidates: {name: π (N, T, 25)} on the held-out split d; see select_and_certify_weights."""
    G = returns(d, gamma)
    weights = {name: trajectory_weights(pi, pi_b, d) for name, pi in candidates.items()}
    return select_and_certify_weights(weights, G, delta, c_grid, split_seed, g_min, g_max, method)
