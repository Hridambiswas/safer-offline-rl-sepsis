"""
Validity and power of the high-confidence certificate (src/rlsepsis/eval/certify.py, Theorem 1).

A small episodic MDP with a KNOWN behaviour policy and exactly computable values:
  H = 3 steps, 4 states, 25 actions; death probability depends on state and action; the
  behaviour policy is stochastic and confounded with the state.
Candidates = behaviour-anchored policies π ∝ π_b exp(S/τ) built from a noisy score S, some of which
are truly worse than π_b and some truly better. Over many independent datasets:
  validity  P(certified AND V(π_deployed) < V(π_b)) ≤ δ
  power     how often a truly better candidate gets certified

    python tests/test_certificate_validity.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.eval.certify import select_and_certify  # noqa: E402

H, S_N, A_N = 3, 4, 25
rng0 = np.random.default_rng(0)
P_DIE = np.clip(0.08 + 0.06 * np.arange(S_N)[:, None] + 0.10 * rng0.random((S_N, A_N)), 0, 0.95)
P_NEXT = rng0.dirichlet(np.ones(S_N), size=(S_N, A_N))                  # s, a -> s'
PI_B = rng0.dirichlet(np.ones(A_N) * 0.6, size=S_N)                      # confounded behaviour


def true_value(pi):
    """Exact V(π) for terminal ±15 (survive all H steps = +15, die = −15)."""
    v = np.full(S_N, 15.0)                         # survived the horizon
    for _ in range(H):
        q = P_DIE * (-15.0) + (1 - P_DIE) * (P_NEXT @ v)
        v = (pi * q).sum(1)
    return float(v.mean())                          # uniform initial state


def simulate(n, rng):
    """n trajectories under π_b, padded to H; returns the dataset dict used by the certifier."""
    a = np.zeros((n, H), int)
    s = np.zeros((n, H), int)
    valid = np.zeros((n, H), np.float32)
    length = np.zeros(n, int)
    died = np.zeros(n, int)
    r_term = np.zeros((n, H), np.float32)
    for i in range(n):
        st = rng.integers(S_N)
        for t in range(H):
            s[i, t] = st
            act = rng.choice(A_N, p=PI_B[st])
            a[i, t] = act
            valid[i, t] = 1
            if rng.random() < P_DIE[st, act]:
                died[i], length[i] = 1, t + 1
                break
            st = rng.choice(S_N, p=P_NEXT[st, act])
        else:
            length[i] = H
        r_term[i, length[i] - 1] = -15.0 if died[i] else 15.0
    return {"a": a, "s": s, "valid": valid, "length": length, "died": died, "r_terminal": r_term}


def anchored(score, tau):
    logit = np.log(PI_B) + score / tau
    p = np.exp(logit - logit.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def deferral(score, tau, states):
    """Anchored policy on `states` only; the clinicians' policy everywhere else (Contribution D)."""
    pi = PI_B.copy()
    pi[states] = anchored(score, tau)[states]
    return pi


def main(n_data=200, n_traj=3000, delta=0.05):
    v_b = true_value(PI_B)
    # true one-step advantage under π_b (good score) and its negation (bad score)
    v = np.full(S_N, 15.0)
    for _ in range(H - 1):
        q = P_DIE * (-15.0) + (1 - P_DIE) * (P_NEXT @ v)
        v = (PI_B * q).sum(1)
    q_b = P_DIE * (-15.0) + (1 - P_DIE) * (P_NEXT @ v)
    rng = np.random.default_rng(1)
    noisy = q_b + rng.normal(0, 3.0, q_b.shape)
    cands = {f"{kind}_tau{t}": anchored(sc, t) for kind, sc in
             (("good", q_b), ("noisy", noisy), ("bad", -q_b)) for t in (0.5, 2.0, 8.0)}
    # deferral-style candidates: change the policy in one or two states only
    for kind, sc in (("good", q_b), ("noisy", noisy), ("bad", -q_b)):
        for t in (0.5, 2.0):
            cands[f"{kind}_defer2_tau{t}"] = deferral(sc, t, [2, 3])
            cands[f"{kind}_defer1_tau{t}"] = deferral(sc, t, [3])
    true_gain = {k: true_value(p) - v_b for k, p in cands.items()}

    print(f"true V(π_b) = {v_b:.3f}; true gains: " +
          ", ".join(f"{k} {g:+.2f}" for k, g in true_gain.items()))
    for method in ("betting", "bernstein"):
        wrong = certified = gain_sum = 0
        for rep in range(n_data):
            d = simulate(n_traj, np.random.default_rng(100 + rep))
            pi_b_traj = PI_B[d["s"]]
            cand_traj = {k: p[d["s"]] for k, p in cands.items()}
            out = select_and_certify(cand_traj, d, pi_b_traj, delta=delta, split_seed=rep,
                                     method=method)
            if out["certified"]:
                certified += 1
                wrong += true_gain[out["selected"]] < 0
                gain_sum += true_gain[out["selected"]]
        print(f"[{method:9s}] datasets {n_data}: certified {certified} ({certified / n_data:.0%}), "
              f"certified-but-worse {wrong} ({wrong / n_data:.1%}; must be ≤ δ = {delta:.0%}), "
              f"mean true gain when deployed {gain_sum / max(certified, 1):+.2f}")
        assert wrong / n_data <= delta, f"{method}: certificate violated its guarantee"
    print("✓ certificate is valid on this MDP (both bounds)")

    # ---------- Theorem 2: a MISSPECIFIED clinician model (uniform floor, as on MIMIC-IV) ----------
    floor = 2e-3
    pi_hat = (1 - A_N * floor) * PI_B + floor                    # π̂_b ≠ π_b; π_b ≤ (1+η) π̂_b
    eta = float(np.max(PI_B / pi_hat) - 1)
    print(f"misspecified clinician model: max π_b/π̂_b − 1 = η = {eta:.4f}")
    # candidates built from π̂_b (as in practice), changing decisions only in state 3
    cands_hat = {}
    for kind, sc in (("good", q_b), ("bad", -q_b)):
        for t in (0.5, 2.0):
            pi = pi_hat.copy()
            pi[3] = anchored(sc, t)[3]
            cands_hat[f"{kind}_defer1_tau{t}"] = pi
    true_gain_hat = {k: true_value(pp) - v_b for k, pp in cands_hat.items()}
    for use_eta in (0.0, eta):
        wrong = certified = 0
        for rep in range(n_data):
            d = simulate(n_traj, np.random.default_rng(500 + rep))
            K = {k: ((d["s"] == 3) & (d["valid"] > 0)).sum(1) for k in cands_hat}
            from rlsepsis.eval.certify import select_and_certify_weights, trajectory_weights
            from rlsepsis.eval.ope import returns
            W = {k: trajectory_weights(pp[d["s"]], pi_hat[d["s"]], d) for k, pp in cands_hat.items()}
            out = select_and_certify_weights(W, returns(d, 1.0), delta=delta, split_seed=rep,
                                             changed=K, eta=use_eta)
            if out["certified"]:
                certified += 1
                wrong += true_gain_hat[out["selected"]] < 0
        print(f"[η = {use_eta:.4f}] certified {certified}/{n_data}, certified-but-worse "
              f"{wrong / n_data:.1%} (must be ≤ {delta:.0%})")
        if use_eta > 0:
            assert wrong / n_data <= delta, "robust certificate violated its guarantee"
    print("✓ Theorem 2: the η-robust certificate stays valid under a misspecified clinician model")


if __name__ == "__main__":
    main()
