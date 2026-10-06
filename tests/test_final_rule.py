"""
The final certification rule (guard at the largest truncation) on a small MDP with a known truth.

Clinicians choose, every 4 h for up to 18 steps, between repeating the current dose (π_b = 0.57) and
changing it (0.43); an episode ends at death. At the first step changing is much safer (hazard 0.002 vs
0.15); later, repeating is only slightly more dangerous (0.0185 vs 0.0175). The clinician model is
accurate for the first decision and under-confident on repeating afterwards, as on MIMIC-IV:
π̂_b(repeat) = 0.57 / 1.07 (a 7 % per-decision error). Two candidates share the same trajectories:
  exploit — defers at the first step, then favours repeating (truly slightly WORSE); its computed
            weights are inflated by the model error, survivors (more changed decisions) most;
  honest  — favours changing at the first step, where the model is accurate, then defers (truly
            BETTER; the local assumption of Remark 4 holds). Its effect exceeds the price of robustness:
            the deflation (1+η)^−K costs ≈ K·η of the value, so a certifiable gain must be larger.
Checks (δ = 0.05, η = 0.02, 100 datasets of 20,000 stays):
  1. the final rule deploys the truly worse candidate in at most δ (+ MC slack) of datasets;
  2. the earlier rule (guard at the selected truncation) is reported for comparison;
  3. the final rule certifies the truly better candidate in most datasets;
  4. inverting the guard (Corollary 6) does not exceed the true per-decision error (0.07).

    python tests/test_final_rule.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.eval.certify import (  # noqa: E402
    eta_lower_bound, improvement_lb, select_and_certify_final, split_halves, weight_mean_check,
)

N, R, DELTA, ETA, T, EARLY = 20_000, 100, 0.05, 0.02, 18, 1
Q_B, ERR = 0.43, 0.07                                          # Q = P(change)
H_CHANGE = [0.002] * EARLY + [0.0175] * (T - EARLY)
H_REPEAT = [0.150] * EARLY + [0.0185] * (T - EARLY)
QHAT_B = [Q_B] * EARLY + [1 - (1 - Q_B) / (1 + ERR)] * (T - EARLY)   # accurate early, 7 % off later
POLICIES = {"exploit": [None] * EARLY + [0.20] * (T - EARLY),        # None = defer
            "honest": [0.80] * EARLY + [None] * (T - EARLY)}
C_GRID = (1.5, 2, 3, 5, 10, 20, 50)


def true_mortality(q):
    s = 1.0
    for t, qt in enumerate(q):
        qt = Q_B if qt is None else qt
        s *= 1 - (qt * H_CHANGE[t] + (1 - qt) * H_REPEAT[t])
    return 1 - s


def dataset(rng, n=N):
    alive = np.ones(n, bool)
    change = np.zeros((n, T), bool)
    steps = np.zeros(n, int)
    for t in range(T):
        a = rng.random(n) < Q_B
        change[:, t] = a
        steps += alive
        died_now = alive & (rng.random(n) < np.where(a, H_CHANGE[t], H_REPEAT[t]))
        alive &= ~died_now
    G = np.where(alive, 15.0, -15.0)
    W, K = {}, {}
    for name, q in POLICIES.items():
        logw = np.zeros(n)
        k = np.zeros(n, int)
        for t, qt in enumerate(q):
            act = steps > t                                   # the step happened
            if qt is None:                                    # deferred: ratio 1
                continue
            ratio = np.where(change[:, t], qt / QHAT_B[t], (1 - qt) / (1 - QHAT_B[t]))
            logw += np.where(act, np.log(ratio), 0.0)
            k += act
        W[name], K[name] = np.exp(logw), k
    return W, K, G


def old_rule(W, G, K, eta, split_seed):
    """Amendment 3: the guard evaluated at the truncation selected on half A."""
    A, B = split_halves(len(G), split_seed)
    best = None
    for name, w in W.items():
        for c in C_GRID:
            if weight_mean_check(w[A], c, DELTA, K[name][A], eta) > 1.0:
                continue
            lb = improvement_lb(w[A], G[A], c, DELTA, K=K[name][A], eta=eta)[0]
            if best is None or lb > best[0]:
                best = (lb, name, c)
    if best is None:
        return None, False
    _, name, c = best
    lb_b = improvement_lb(W[name][B], G[B], c, DELTA, K=K[name][B], eta=eta)[0]
    return name, bool(lb_b >= 0 and weight_mean_check(W[name][B], c, DELTA, K[name][B], eta) <= 1.0)


def main():
    m_b = true_mortality([None] * T)
    dm = {k: 100 * (true_mortality(q) - m_b) for k, q in POLICIES.items()}
    print(f"true mortality change vs clinicians (pp): exploit {dm['exploit']:+.2f}, honest {dm['honest']:+.2f}")
    assert dm["exploit"] > 0 > dm["honest"]
    rng = np.random.default_rng(2026)
    worse_final = worse_old = honest_final = 0
    eta_l = []
    for r in range(R):
        W, K, G = dataset(rng)
        one = {"exploit": W["exploit"]}, G, {"exploit": K["exploit"]}
        worse_final += select_and_certify_final(one[0], G, one[2], ETA, DELTA, C_GRID, split_seed=r)["certified"]
        worse_old += old_rule(one[0], G, one[2], ETA, r)[1]
        both = select_and_certify_final(W, G, K, ETA, DELTA, C_GRID, split_seed=r)
        assert not (both["certified"] and both["selected"] == "exploit")
        honest_final += bool(both["certified"] and both["selected"] == "honest")
        if r < 20:
            _, B = split_halves(len(G), r)
            eta_l.append(eta_lower_bound(W["exploit"][B], K["exploit"][B]))
    eta_l = np.array(eta_l)
    print(f"truly worse candidate deployed — final rule: {worse_final}/{R}; earlier rule: {worse_old}/{R}")
    print(f"truly better candidate certified by the final rule (both offered): {honest_final}/{R}")
    print(f"inverted guard η_L for the exploit (true error {ERR}): {eta_l.min():.4f}–{eta_l.max():.4f}")
    assert worse_final <= 10, "final rule must keep the error rate near δ"
    assert honest_final >= 50, "final rule should keep power for a well-specified deferring candidate"
    assert np.mean(eta_l > ERR + 0.0025) <= 0.1, "η_L must not exceed the true per-decision error"
    print("all checks passed")


if __name__ == "__main__":
    main()
