"""
Step 20 — Simulator validation of the final certification rule (METHOD VALIDATION ONLY; never mixed with
MIMIC-IV / eICU results).

On the same simulated datasets as s13 (same seeds), with the same support models and the same
"+ A + B + C" learner, the 216-candidate grid of the final protocol is certified on fresh certification
sets of 1,500 / 5,000 / 20,000 stays at η ∈ {0.01, 0.02, 0.05} by three rules:
  amendment2  selection on half A by the lower bound; guard at the selected truncation on half B only
  amendment3  guard at the selected truncation in selection and on half B
  final       guard at the largest truncation (c = 50) in selection and on half B
Because the simulator knows the clinicians' true policy, it also measures the clinician model's TRUE
error on the decisions a selected candidate changes (geometric-mean inflation of the computed weights,
and the largest visited ratio π_b / π̂_b) and checks the inverted guard η_L against it (Corollary 6).

Outputs: results/<dataset>/simulator_final/{rep<k>.json, rules.csv, summary.md}

    python pipeline/s20_sim_final_rule.py --parallel 2
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.baselines import train_deadend  # noqa: E402
from rlsepsis.algos.q_learning import Transitions, anchored_policy, epsilon_greedy, q_values, train_q  # noqa: E402
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.eval.certify import (  # noqa: E402
    eta_lower_bound, improvement_lb, select_and_certify_final, select_and_certify_weights, split_halves,
    trajectory_weights, weight_mean_check,
)
from rlsepsis.eval.ope import fqe, returns  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel  # noqa: E402
from rlsepsis.models.coverage import Coverage  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402
from rlsepsis.sim.sepsis_sim import behaviour_probs, generate, true_mortality  # noqa: E402

_spec = importlib.util.spec_from_file_location("s13", Path(__file__).with_name("s13_simulator.py"))
s13 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s13)

ETAS = (0.01, 0.02, 0.05)
DELTA = 0.05
C_GRID = (1.5, 2, 3, 5, 10, 20, 50)


def rule_amendment3(W, G, K, eta, split_seed):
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
        return None, False, np.nan
    _, name, c = best
    lb_b = improvement_lb(W[name][B], G[B], c, DELTA, K=K[name][B], eta=eta)[0]
    ok = lb_b >= 0 and weight_mean_check(W[name][B], c, DELTA, K[name][B], eta) <= 1.0
    return name, bool(ok), -100.0 * lb_b / 30.0


def run_replicate(rep, cfg, dev, fast=False):
    t0 = time.time()
    set_seed(rep)
    q = cfg["qnet"]
    q["train_steps"] = 600 if fast else 10_000
    q["eval_every"] = 300 if fast else 2_500
    cfg["deadend"]["train_steps"] = 300 if fast else 5_000
    cfg["behavior"]["max_epochs"] = 3 if fast else 100
    ev = cfg["evaluation"]
    fqe_sel = 100 if fast else 1_000
    scale_n = 10 if fast else 1
    B0 = s13.B0

    base = 100_000 * (rep + 1)                                   # the same datasets as s13
    tr = s13.add_rewards(generate(s13.N_TRAIN // scale_n, seed=base + 1, hazard_intercept=B0), cfg)
    va = s13.add_rewards(generate(s13.N_VAL // scale_n, seed=base + 2, hazard_intercept=B0), cfg)
    sc = s13.Scaler(tr["S"], tr["valid"])
    X = {"train": sc(tr["S"]), "val": sc(va["S"])}

    bm = BehaviorModel(X["train"].shape[-1], cfg, dev, seed=rep)
    bm.fit(X["train"], tr, X["val"], va, log=lambda *_: None)
    pib_tr = bm.proba(X["train"])
    vt = tr["valid"] > 0
    stay = np.broadcast_to(np.arange(vt.shape[0])[:, None], vt.shape)
    cov = Coverage(k=cfg["cql"]["knn_k"]).fit(X["train"][vt], dev, groups=stay[vt])
    nhat_tr = cov.counts(X["train"], dev, groups=stay) * vt
    dead = train_deadend(Transitions(X["train"], tr, "r_terminal").to(dev), cfg, dev, seed=rep,
                         log=lambda *_: None)

    def select_greedy(model):
        a = q_values(model, X["val"], dev)[0].argmax(-1)
        _, V = fqe(X["val"], va, epsilon_greedy(a, ev["epsilon"]), 1.0, dev, steps=fqe_sel, seed=rep)
        return float(V[:, 0].mean())

    spec = {"head": "factored", "ensemble": 5, "alpha_mode": "bound", "dose_aware": True,
            "alpha0": cfg["cql"]["alpha0"], "lambda_f": cfg["cql"]["lambda_fluid"],
            "lambda_v": cfg["cql"]["lambda_vaso"]}
    trans = Transitions(X["train"], tr, "r_shaped", {"nhat": nhat_tr, "pib": pib_tr}).to(dev)
    ours, _ = train_q(spec, trans, cfg, dev, seed=rep, select=select_greedy, log=lambda *_: None)

    def d_fn(tau, n_min, margin, kappa, delta_d):
        def f(x_raw):
            xs = sc(x_raw)
            mu, sd = q_values(ours, xs, dev)
            pi, defer = anchored_policy(mu, sd, bm.proba(xs), cov.counts(xs, dev), kappa, tau, n_min,
                                        q_values(dead, xs, dev)[0], delta_d, margin=margin)
            return np.where(defer[..., None], behaviour_probs(x_raw), pi)
        return f

    m_b = true_mortality(behaviour_probs, s13.N_TRUTH // scale_n, seed=base + 9, hazard_intercept=B0)

    # ---- the 216-candidate grid of the final protocol ----
    mu_tr, sd_tr = q_values(ours, X["train"], dev)
    train_n = nhat_tr[vt]
    n_grid = [0.0, float(np.quantile(train_n, 0.5)), float(np.quantile(train_n, 0.9))]
    grid = []
    for kappa in (0.0, 1.0):
        S_tr = mu_tr - kappa * sd_tr
        adv = (S_tr.max(-1) - (pib_tr * S_tr).sum(-1))[vt]
        for mg in (0.0, float(np.quantile(adv, 0.75)), float(np.quantile(adv, 0.95))):
            for tau in s13.TAUS:
                for n_min in n_grid:
                    for dd in (0.5, 0.8):
                        grid.append((tau, n_min, mg, kappa, dd))

    rows, true_cache = [], {}
    for n_cert in s13.CERT_SIZES:
        cd = s13.add_rewards(generate(n_cert // scale_n, seed=base + 20 + n_cert, hazard_intercept=B0), cfg)
        xc = sc(cd["S"])
        mu_c, sd_c = q_values(ours, xc, dev)
        pb_c = bm.proba(xc)
        pb_true = behaviour_probs(cd["S"].reshape(-1, cd["S"].shape[-1])).reshape(pb_c.shape)
        nh_c = cov.counts(xc, dev) * (cd["valid"] > 0)
        qd_c = q_values(dead, xc, dev)[0]
        vc = cd["valid"] > 0
        W, K, Wtrue, names = {}, {}, {}, {}
        for p in grid:
            nm = "tau={:g}|n_min={:g}|margin={:.4f}|kappa={:g}|delta={:g}".format(*p)
            pi, defer = anchored_policy(mu_c, sd_c, pb_c, nh_c, p[3], p[0], p[1], qd_c, p[4], margin=p[2])
            W[nm] = trajectory_weights(pi, pb_c, cd)
            K[nm] = ((~defer) & vc).sum(1)
            Wtrue[nm] = trajectory_weights(np.where(defer[..., None], pb_true, pi), pb_true, cd)
            names[nm] = p
        G = returns(cd, 1.0)
        for eta in ETAS:
            res = {}
            a2 = select_and_certify_weights(W, G, delta=DELTA, split_seed=rep, changed=K, eta=eta)
            res["amendment2"] = (a2["selected"], a2["certified"], a2["mortality_change_ub_pp"])
            res["amendment3"] = rule_amendment3(W, G, K, eta, rep)
            fi = select_and_certify_final(W, G, K, eta, delta=DELTA, split_seed=rep)
            res["final"] = (fi["selected"], fi["certified"], fi["mortality_change_ub_pp"])
            _, B = split_halves(len(G), rep)
            for rule, (sel, cert, bound) in res.items():
                row = {"rep": rep, "n_cert": n_cert, "eta": eta, "rule": rule, "selected": sel,
                       "certified": bool(cert), "bound_pp": bound}
                if sel is not None:
                    if sel not in true_cache:
                        true_cache[sel] = true_mortality(d_fn(*names[sel]), s13.N_TRUTH // scale_n,
                                                         seed=base + 9, hazard_intercept=B0)
                    w, wt, k = W[sel][B], Wtrue[sel][B], K[sel][B]
                    m = (w > 0) & (wt > 0) & (k > 0)
                    infl = (float(np.exp(np.mean(np.log(w[m] / wt[m])) / np.mean(k[m]))) - 1
                            if m.any() else 0.0)
                    # local A2: largest visited ratio pi_b / pi_hat_b over changed decisions and the doses
                    # the candidate can choose there (half B) — what Corollary 6's eta_L bounds from below
                    p_ = names[sel]
                    pi_s, df_s = anchored_policy(mu_c, sd_c, pb_c, nh_c, p_[3], p_[0], p_[1], qd_c, p_[4],
                                                 margin=p_[2])
                    msk = ((~df_s) & vc)[B][..., None] & (pi_s[B] > 1e-12)
                    rmax = float((pb_true[B] / pb_c[B])[msk].max() - 1) if msk.any() else 0.0
                    row.update({"true_dMort_selected_pp": 100 * (true_cache[sel] - m_b),
                                "changed_per_stay": float(K[sel].mean()),
                                "true_inflation_per_decision": infl, "true_max_ratio_minus1": rmax,
                                "eta_L": eta_lower_bound(w, k)})
                row["true_dMort_deployed_pp"] = row.get("true_dMort_selected_pp", 0.0) if cert else 0.0
                rows.append(row)
        print(f"  rep {rep}: certification set {n_cert} done", flush=True)
    return {"rep": rep, "clinician_mortality": m_b, "rows": rows, "minutes": round((time.time() - t0) / 60, 1)}


def summarize(root):
    reps = [json.loads(p.read_text()) for p in sorted(root.glob("rep*.json"))]
    D = pd.DataFrame([r for x in reps for r in x["rows"]])
    D.to_csv(root / "rules.csv", index=False)
    D["worse"] = D["certified"] & (D["true_dMort_deployed_pp"] > 0)
    D["overclaim"] = D["certified"] & (D["bound_pp"] < D["true_dMort_selected_pp"])
    sel = D["selected"].notna()
    D["eta_L_valid"] = D["eta_L"] <= D["true_max_ratio_minus1"] + 0.0025
    g = D.groupby(["rule", "eta", "n_cert"]).agg(
        datasets=("rep", "nunique"), power=("certified", "mean"), wrong_worse=("worse", "mean"),
        overclaims=("overclaim", "mean"),
        gain_when_certified_pp=("true_dMort_deployed_pp", lambda x: float(x[D.loc[x.index, "certified"]].mean())
                                if D.loc[x.index, "certified"].any() else float("nan")),
        changed_per_stay=("changed_per_stay", "mean"),
        true_inflation=("true_inflation_per_decision", "mean")).round(3)
    lines = ["# Simulator validation of the final certification rule (method validation only)", "",
             f"{len(reps)} simulated datasets; δ = {DELTA}; 216 candidates.", "", g.to_markdown(), "",
             f"Inverted guard η_L ≤ the largest true ratio π_b/π̂_b − 1 visited at the selected candidate's "
             f"changed decisions (+ grid step): {100 * D.loc[sel, 'eta_L_valid'].mean():.1f} % of "
             f"{int(sel.sum())} selected candidates (Corollary 6 requires ≥ 95 %)."]
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config()
    root = path(cfg, "results", cfg["dataset"], "simulator_final_fast" if args.fast else "simulator_final")
    dev = device()
    if args.worker:
        for rep in args.seeds:
            out = run_replicate(rep, cfg, dev, args.fast)
            (root / f"rep{rep}.json").write_text(json.dumps(out, indent=1, default=float))
            print(f"  replicate {rep} done in {out['minutes']} min", flush=True)
        return
    todo = [r for r in range(args.reps) if not (root / f"rep{r}.json").exists()]
    extra = ["--fast"] if args.fast else []
    for i in range(0, len(todo), args.parallel):
        if not run_workers(Path(__file__), todo[i:i + args.parallel], extra):
            sys.exit(1)
    summarize(root)


if __name__ == "__main__":
    main()
