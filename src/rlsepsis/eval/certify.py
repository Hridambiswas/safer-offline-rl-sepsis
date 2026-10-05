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

Robust version (Theorem 2): if the clinician model may err by a factor (1 + η) per decision, each
trajectory's weight is deflated by (1 + η)^(−K_i), K_i = number of decisions the policy changed
(non-deferred steps). The bound then stays valid under that misspecification; the largest η a
certificate survives is its robustness value. Deferral (small K_i) is what makes it robust.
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


def improvement_lb(w, G, c, delta, g_min=-15.0, g_max=15.0, method="betting", K=None, eta=0.0):
    """
    (1 − δ) lower bound on V(π_e) − V(π_b) from trajectories with weights w and returns G,
    truncating the weights at c ≥ 1. With K (changed decisions per trajectory) and η > 0, weights
    are deflated by (1 + η)^(−K) first (Theorem 2: valid if the clinician model errs by at most a
    factor 1 + η per decision). Returns (lower bound, point estimate of the truncated mean).
    method: "betting" (default, Waudby-Smith & Ramdas 2024) or "bernstein" (Maurer & Pontil 2009).
    """
    span = g_max - g_min
    gp = np.asarray(G, float) - g_min
    w = np.asarray(w, float)
    if K is not None and eta > 0:
        w = w * (1.0 + eta) ** (-np.asarray(K, float))
    x = (np.minimum(w, c) - 1.0) * gp
    lo, hi = -span, (c - 1.0) * span
    bound = (betting_lb(x, lo, hi, delta) if method == "betting"
             else empirical_bernstein_lb(x, lo, hi, delta))
    return bound, float(x.mean())


def split_halves(n, seed=2026):
    """Fixed random split of n held-out trajectories into selection (A) and certification (B)."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def robustness_value(w, G, K, c, delta, g_min=-15.0, g_max=15.0, method="betting", iters=30):
    """Largest η ∈ [0, 1] for which the (1 − δ) robust bound stays ≥ 0 (0 if not certified at η = 0)."""
    if improvement_lb(w, G, c, delta, g_min, g_max, method, K, 0.0)[0] < 0:
        return 0.0
    lo, hi = 0.0, 1.0
    if improvement_lb(w, G, c, delta, g_min, g_max, method, K, hi)[0] >= 0:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if improvement_lb(w, G, c, delta, g_min, g_max, method, K, mid)[0] >= 0:
            lo = mid
        else:
            hi = mid
    return lo


def weight_mean_check(w, c, delta, K=None, eta=0.0):
    """
    Falsification test of A2: under a correct clinician model E[min(w, c)] ≤ E[w] = 1. Returns the
    (1 − δ) lower bound of E[min(w', c)] (w' deflated as in Theorem 2); > 1 means the clinician model
    demonstrably mis-states the probability of the actions this policy favours.
    """
    w = np.asarray(w, float)
    if K is not None and eta > 0:
        w = w * (1.0 + eta) ** (-np.asarray(K, float))
    return betting_lb(np.minimum(w, c), 0.0, c, delta)


def select_and_certify_weights(weights, G, delta=0.05, c_grid=(1.5, 2, 3, 5, 10, 20, 50),
                               split_seed=2026, g_min=-15.0, g_max=15.0, method="betting",
                               changed=None, eta=0.0):
    """
    weights: {candidate name: per-trajectory importance weight w_i (N,)} on the held-out split,
    G: returns (N,). Selection on half A (lower bound maximised over candidates × c, each at level
    δ, for ranking only); the chosen (candidate, c) is certified ONCE on half B at level δ.
    The half-B bound of every other candidate is reported for description only.
    """
    A, B = split_halves(len(G), split_seed)
    table, best = {}, None
    for name, w in weights.items():
        K = None if changed is None else changed[name]
        kA, kB = (None, None) if K is None else (K[A], K[B])
        row = {"ess_full": float(w.sum() ** 2 / max((w ** 2).sum(), 1e-300)),
               "max_w": float(w.max()), "share_w_ne_1": float(np.mean(np.abs(w - 1) > 1e-9)),
               "mean_changed_steps": float(np.mean(K)) if K is not None else float("nan")}
        lbA = {c: improvement_lb(w[A], G[A], c, delta, g_min, g_max, method, kA, eta)[0]
               for c in c_grid}
        c_star = max(lbA, key=lbA.get)
        lbB, meanB = improvement_lb(w[B], G[B], c_star, delta, g_min, g_max, method, kB, eta)
        lbB0, _ = improvement_lb(w[B], G[B], c_star, delta, g_min, g_max, method)
        row.update({"lb_A": lbA[c_star], "c_A": c_star, "lb_B": lbB, "lb_B_eta0": lbB0,
                    "mean_trunc_B": meanB})
        table[name] = row
        if best is None or row["lb_A"] > table[best]["lb_A"]:
            best = name
    lb_cert = table[best]["lb_B"]
    wb, cb = weights[best], table[best]["c_A"]
    kb = None if changed is None else changed[best]
    guard = weight_mean_check(wb[B], cb, delta, None if kb is None else kb[B], eta)
    rob = (robustness_value(wb[B], G[B], kb[B], cb, delta, g_min, g_max, method)
           if kb is not None else float("nan"))
    # value V = 15 (1 − 2 p): a lower bound L on ΔV is an upper bound −L/30 on the mortality change
    return {"selected": best, "c": table[best]["c_A"], "lb_value": lb_cert,
            "mortality_change_ub_pp": -100.0 * lb_cert / (g_max - g_min),
            "certified": bool(lb_cert >= 0.0 and guard <= 1.0), "delta": delta, "method": method,
            "eta": eta, "lb_value_eta0": table[best]["lb_B_eta0"],
            "weight_mean_lb": guard, "a2_falsified": bool(guard > 1.0),
            "robustness_eta": rob, "n_A": int(len(A)), "n_B": int(len(B)), "table": table}


def select_and_certify(candidates, d, pi_b, delta=0.05, c_grid=(1.5, 2, 3, 5, 10, 20, 50),
                       gamma=1.0, split_seed=2026, g_min=-15.0, g_max=15.0, method="betting"):
    """candidates: {name: π (N, T, 25)} on the held-out split d; see select_and_certify_weights."""
    G = returns(d, gamma)
    weights = {name: trajectory_weights(pi, pi_b, d) for name, pi in candidates.items()}
    return select_and_certify_weights(weights, G, delta, c_grid, split_seed, g_min, g_max, method)
