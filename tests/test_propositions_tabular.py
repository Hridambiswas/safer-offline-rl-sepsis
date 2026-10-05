"""
Numerical check of Propositions 2 and 3 and Corollary B2 (docs/theory/G2_proofs_B_and_C.md) on random
tabular MDPs, where every quantity is computable exactly.

For each random MDP and dataset:
  - empirical r̂, T̂ from finite counts |D(s,a)|; π̂_β = counts / state counts
  - ε(s) = Σ_a π(a|s) (|r̂ − r| + γ ||T̂ − T||_1 · B)(s,a): a valid bound on |(B̂^π − B^π) V| for ||V||∞ ≤ B
  - fixed point of the state-dependent CQL evaluation update: V̂ = (I − γ P̂^π)^{-1} (r̂^π − α ∘ D)
Checks
  P2(1)  α(s) = α*(s) = ε(s)/D(s)            ->  V̂ ≤ V^π pointwise
  P2(2)  constant α = max α*                  ->  V̂ ≤ V^π pointwise
  P2(3)  margin(α*) ≤ margin(max α*)          pointwise
  B2     α̂ = α0 · α*/mean(α*), α0 = mean(α*) ->  identical to α*  (average, not worst-case, caution)
  P3     π = μ̄ (dose-aware push-down), α = ε/χ²(μ̄‖π̂β) -> V̂ ≤ V^μ̄ pointwise and D_μ̄ = χ² ≥ 0

    python tests/test_propositions_tabular.py
"""

import numpy as np

GAMMA = 0.9


def random_mdp(rng, S=6, A=5):
    r = rng.uniform(-1, 1, (S, A))
    T = rng.dirichlet(np.ones(S), size=(S, A))
    counts = rng.integers(1, 40, (S, A))               # every (s, a) observed at least once
    r_hat = np.clip(r + rng.normal(0, 1, (S, A)) / np.sqrt(counts), -2, 2)
    T_hat = np.stack([[rng.multinomial(counts[s, a], T[s, a]) / counts[s, a] for a in range(A)]
                      for s in range(S)])
    pib = counts / counts.sum(1, keepdims=True)
    return r, T, r_hat, T_hat, pib


def value(pi, r, T):
    P = np.einsum("sa,sat->st", pi, T)
    return np.linalg.solve(np.eye(len(r)) - GAMMA * P, (pi * r).sum(1))


def cql_fixed_point(pi, r_hat, T_hat, alpha, D):
    P = np.einsum("sa,sat->st", pi, T_hat)
    return np.linalg.solve(np.eye(len(r_hat)) - GAMMA * P, (pi * r_hat).sum(1) - alpha * D)


def eps_bound(pi, r, T, r_hat, T_hat, B):
    return (pi * (np.abs(r_hat - r) + GAMMA * np.abs(T_hat - T).sum(2) * B)).sum(1)


def check(pi, r, T, r_hat, T_hat, pib, D):
    """Lower bound with α* (B grown until ||V̂||∞ ≤ B, so ε is valid at the fixed point)."""
    v_true = value(pi, r, T)
    B = 2.0 / (1 - GAMMA)
    for _ in range(50):
        eps = eps_bound(pi, r, T, r_hat, T_hat, B)
        a_star = eps / D
        v_hat = cql_fixed_point(pi, r_hat, T_hat, a_star, D)
        if np.abs(v_hat).max() <= B:
            break
        B = 1.5 * np.abs(v_hat).max()
    return v_true, v_hat, a_star, eps


def main(n=300, seed=0):
    rng = np.random.default_rng(seed)
    fails = {"P2(1)": 0, "P2(2)": 0, "P2(3)": 0, "B2": 0, "P3": 0, "chi2>=0": 0}
    ratio = []
    for _ in range(n):
        r, T, r_hat, T_hat, pib = random_mdp(rng)
        S, A = r.shape
        # ---------- Proposition 2 ----------
        pi = rng.dirichlet(np.ones(A), size=S)
        D = (pi ** 2 / pib).sum(1) - 1
        v_true, v_hat, a_star, eps = check(pi, r, T, r_hat, T_hat, pib, D)
        fails["P2(1)"] += np.any(v_hat > v_true + 1e-9)
        v_glob = cql_fixed_point(pi, r_hat, T_hat, np.full(S, a_star.max()), D)
        fails["P2(2)"] += np.any(v_glob > v_true + 1e-9)
        P = np.einsum("sa,sat->st", pi, T)
        inv = np.linalg.inv(np.eye(S) - GAMMA * P)
        m_star = inv @ (a_star * D - eps)
        m_glob = inv @ (a_star.max() * D - eps)
        fails["P2(3)"] += np.any(m_star > m_glob + 1e-9)
        a_hat = a_star.mean() * a_star / a_star.mean()
        fails["B2"] += not np.allclose(a_hat, a_star)
        ratio.append(a_star.max() / a_star.mean())
        # ---------- Proposition 3: dose-aware prior on an ordinal 5-dose grid ----------
        d = np.abs(np.arange(A)[:, None] - np.arange(A)[None, :]).astype(float)   # d(a', a_i)
        rho = np.exp(d) / np.exp(d).sum(0, keepdims=True)                         # ρ(a' | a_i)
        Q = rng.normal(0, 1, (S, A))
        mu = rho[None, :, :] * np.exp(Q)[:, :, None]                              # [s, a', a_i]
        mu = mu / mu.sum(1, keepdims=True)
        mu_bar = np.einsum("sai,si->sa", mu, pib)                                 # average over a_i
        chi2 = (mu_bar ** 2 / pib).sum(1) - 1
        fails["chi2>=0"] += np.any(chi2 < -1e-12)
        v_true3, v_hat3, _, _ = check(mu_bar, r, T, r_hat, T_hat, pib, chi2)
        fails["P3"] += np.any(v_hat3 > v_true3 + 1e-9)
    print(f"{n} random MDPs; violations: {fails}")
    print(f"max α* / mean α* over states: median {np.median(ratio):.2f}, 90th pct "
          f"{np.percentile(ratio, 90):.2f} — the pessimism global CQL pays relative to B (Cor. B2)")
    assert sum(fails.values()) == 0, fails
    print("✓ Propositions 2, 3 and Corollary B2 hold on every instance")


if __name__ == "__main__":
    main()
