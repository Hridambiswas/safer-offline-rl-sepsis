"""
Step 13 — Simulator experiment: METHOD VALIDATION ONLY (goal G3). Not clinical evidence; reported in
its own section and never mixed with MIMIC-IV / eICU results.

For each of R independent simulated datasets (src/rlsepsis/sim/sepsis_sim.py; the true value of any
policy is known by simulating fresh patients):
  data         train 10,000 / validation 3,000 / test 5,000 stays from the clinicians' policy
  support      clinician model π̂_b, coverage n̂, dead-end network — exactly as on the real data
  methods      clinicians (true π_b), behaviour cloning, Dueling DDQN, CQL α = 0.1 (replication),
               + A + B + C (ours_ABC), SPIBB-DQN, D at fixed τ (frontier), certified D (Theorems 1–2)
  truth        true mortality of every policy on 20,000 fresh patients
  checks       (i) OPE (WIS / FQE / WDR, same-estimator Δ, bootstrap CI) vs the truth: error, coverage,
                   ranking (Spearman)
               (ii) certificate validity: never certify a policy that is truly worse (rate ≤ δ)
               (iii) certificate power and validity vs certification-set size (1,500 / 5,000 /
                    20,000 stays) × robustness η ∈ {0, 0.01, 0.02, 0.05} × candidate family
                    ("deferral": Amendment-1 thresholds; "full": also no / light deferral)
               (iv) the true deviation–benefit frontier of D vs its estimate

Outputs: results/<dataset>/simulator/{rep<k>.json, methods.csv, certificates.csv, frontier.csv,
         summary.md}, figures/<dataset>/simulator/*.png

    python pipeline/s13_simulator.py              # R = 10 replicates, 5 in parallel
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.baselines import spibb_policy, train_deadend, train_spibb  # noqa: E402
from rlsepsis.algos.q_learning import (  # noqa: E402
    Transitions, anchored_policy, epsilon_greedy, q_values, train_q,
)
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.data.preprocess import rewards  # noqa: E402
from rlsepsis.eval.certify import select_and_certify_weights, trajectory_weights  # noqa: E402
from rlsepsis.eval.ope import clinician_reference, evaluate, fqe, returns  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel  # noqa: E402
from rlsepsis.models.coverage import Coverage  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402
from rlsepsis.sim.sepsis_sim import (  # noqa: E402
    N_ACT, behaviour_probs, generate, true_mortality,
)

B0 = -4.9                      # hazard intercept: clinicians' mortality ≈ 27 % (as MIMIC-IV)
N_TRAIN, N_VAL, N_TEST, N_TRUTH = 10_000, 3_000, 5_000, 20_000
CERT_SIZES = (1_500, 5_000, 20_000)
TAUS = (1.0, 2.0, 3.0, 5.0, 10.0, 30.0)
ETA0, DELTA = 0.05, 0.05
ETAS = (0.0, 0.01, 0.02, 0.05)       # certificate robustness levels (power / validity curve)


def add_rewards(d, cfg):
    n, T = d["a"].shape
    for k in ("r_terminal", "r_original", "r_shaped"):
        d[k] = np.zeros((n, T), np.float32)
    for i in range(n):
        L = int(d["length"][i])
        term, orig, shaped = rewards(d["sofa"][i, :L], d["lactate"][i, :L], d["map"][i, :L],
                                     int(d["died"][i]), L, cfg)
        d["r_terminal"][i, :L], d["r_original"][i, :L], d["r_shaped"][i, :L] = term, orig, shaped
    return d


class Scaler:
    def __init__(self, S, valid):
        x = S[valid > 0]
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6

    def __call__(self, S):
        return ((S - self.mu) / self.sd).astype(np.float32)


def run_replicate(rep, cfg, dev, fast=False):
    t0 = time.time()
    set_seed(rep)
    q = cfg["qnet"]
    q["train_steps"] = 600 if fast else 10_000
    q["eval_every"] = 300 if fast else 2_500
    cfg["deadend"]["train_steps"] = 300 if fast else 5_000
    cfg["behavior"]["max_epochs"] = 3 if fast else 100
    ev = cfg["evaluation"]
    fqe_sel, fqe_eval = (100, 200) if fast else (1_000, 4_000)
    nb = 30 if fast else 300
    scale_n = 10 if fast else 1

    base = 100_000 * (rep + 1)
    tr = add_rewards(generate(N_TRAIN // scale_n, seed=base + 1, hazard_intercept=B0), cfg)
    va = add_rewards(generate(N_VAL // scale_n, seed=base + 2, hazard_intercept=B0), cfg)
    te = add_rewards(generate(N_TEST // scale_n, seed=base + 3, hazard_intercept=B0), cfg)
    sc = Scaler(tr["S"], tr["valid"])
    X = {"train": sc(tr["S"]), "val": sc(va["S"]), "test": sc(te["S"])}
    D = {"train": tr, "val": va, "test": te}

    # ---- support models (as on the real data) ----
    bm = BehaviorModel(X["train"].shape[-1], cfg, dev, seed=rep)
    bm.fit(X["train"], tr, X["val"], va, log=lambda *_: None)
    pib = {s: bm.proba(X[s]) for s in X}
    vt = tr["valid"] > 0
    stay = np.broadcast_to(np.arange(vt.shape[0])[:, None], vt.shape)
    cov = Coverage(k=cfg["cql"]["knn_k"]).fit(X["train"][vt], dev, groups=stay[vt])
    nhat = {s: cov.counts(X[s], dev, groups=stay if s == "train" else None) * (D[s]["valid"] > 0)
            for s in X}
    dead = train_deadend(Transitions(X["train"], tr, "r_terminal").to(dev), cfg, dev, seed=rep,
                         log=lambda *_: None)
    qdead = {s: q_values(dead, X[s], dev)[0] for s in X}

    def online(fn):
        """Wrap a function of the SCALED observation into one of the raw observation."""
        return lambda x: fn(sc(x))

    def val_fqe(pi):
        _, V = fqe(X["val"], va, pi, 1.0, dev, steps=fqe_sel, seed=rep)
        return float(V[:, 0].mean())

    def greedy_fn(model):
        def f(xs):
            a = q_values(model, xs, dev)[0].argmax(-1)
            return epsilon_greedy(a, ev["epsilon"])
        return f

    def select_greedy(model):
        return val_fqe(greedy_fn(model)(X["val"]))

    policies = {"clinicians": behaviour_probs}
    policies["bc"] = online(lambda xs: epsilon_greedy(bm.proba(xs).argmax(-1), ev["epsilon"]))
    trans = {r: Transitions(X["train"], tr, r, {"nhat": nhat["train"], "pib": pib["train"]}).to(dev)
             for r in ("r_original", "r_shaped")}
    models = {}
    specs = {"ddqn": ({"head": "dueling", "alpha_mode": None}, "r_original"),
             "cql_spec": ({"head": "plain", "alpha_mode": "global"}, "r_original"),
             "ours_ABC": ({"head": "factored", "ensemble": 5, "alpha_mode": "bound",
                           "dose_aware": True, "lambda_f": cfg["cql"]["lambda_fluid"],
                           "lambda_v": cfg["cql"]["lambda_vaso"]}, "r_shaped")}
    for name, (spec, rk) in specs.items():
        spec = dict(spec, alpha0=cfg["cql"]["alpha0"])
        models[name], _ = train_q(spec, trans[rk], cfg, dev, seed=rep, select=select_greedy,
                                  log=lambda *_: None)
        policies[name] = online(greedy_fn(models[name]))
    # SPIBB
    trz = trans["r_original"]
    n_sa = trz.nhat * np.take_along_axis(trz.pib, trz.a[:, None], 1)[:, 0]
    n_wedge = float(np.quantile(n_sa, 0.25))

    def spibb_fn(model):
        def f(xs):
            mu, _ = q_values(model, xs, dev)
            pb = bm.proba(xs)
            return spibb_policy(mu, pb, cov.counts(xs, dev)[..., None] * pb, n_wedge).astype(np.float32)
        return f
    models["spibb"] = train_spibb(trz, cfg, dev, n_wedge, seed=rep,
                                  select=lambda m: val_fqe(spibb_fn(m)(X["val"])), log=lambda *_: None)
    policies["spibb"] = online(spibb_fn(models["spibb"]))

    # ---- D: behaviour-anchored deferral on ours_ABC; deferred states -> the TRUE clinician acts ----
    ours = models["ours_ABC"]

    def d_fn(tau, n_min, margin, kappa, delta_d):
        def f(x_raw):
            xs = sc(x_raw)
            mu, sd = q_values(ours, xs, dev)
            pb = bm.proba(xs)
            pi, defer = anchored_policy(mu, sd, pb, cov.counts(xs, dev), kappa, tau, n_min,
                                        q_values(dead, xs, dev)[0], delta_d, margin=margin)
            return np.where(defer[..., None], behaviour_probs(x_raw), pi)
        return f

    for tau in TAUS:                                   # frontier: fixed eligibility, varying τ
        policies[f"D_tau{tau:g}"] = d_fn(tau, 0.0, 0.0, 0.5, 0.8)

    # ---- truth ----
    truth = {k: true_mortality(f, N_TRUTH // scale_n, seed=base + 9, hazard_intercept=B0)
             for k, f in policies.items()}
    m_b = truth["clinicians"]

    # ---- OPE on the test split vs truth ----
    ref = clinician_reference(X["test"], te, pib["test"], 1.0, dev, fqe_eval, seed=rep)
    rows = []
    for k, f in policies.items():
        pi_test = f(te["S"].reshape(-1, te["S"].shape[-1])).reshape(te["S"].shape[:2] + (N_ACT,))
        pi_test = pi_test.astype(np.float32)
        ope, _ = evaluate(X["test"], te, pi_test, pib["test"], 1.0, dev, fqe_eval, n_boot=nb,
                          seed=rep, boot_seed=11, ref=ref)
        true_d = 100 * (truth[k] - m_b)
        row = {"rep": rep, "method": k, "true_mortality": truth[k], "true_dMort_pp": true_d,
               "ESS": ope["ESS"]}
        for est in ("WDR", "FQE", "WIS"):
            mid, lo, hi = (-100 * ope[f"r{est}"] / 30, -100 * ope[f"r{est}_hi"] / 30,
                           -100 * ope[f"r{est}_lo"] / 30)
            row.update({f"{est}_dMort_pp": mid, f"{est}_lo": lo, f"{est}_hi": hi,
                        f"{est}_covers": bool(lo <= true_d <= hi)})
        rows.append(row)

    # ---- certificate (Theorems 1–2, Amendment-1 protocol) for several certification sizes ----
    mu_tr, sd_tr = q_values(ours, X["train"], dev)
    train_n = nhat["train"][vt]
    n_grid = [float(np.quantile(train_n, qq)) for qq in (0.5, 0.75, 0.9)]
    grid, family = [], {}
    for kappa in (0.0, 1.0):
        S_tr = mu_tr - kappa * sd_tr
        adv = (S_tr.max(-1) - (pib["train"] * S_tr).sum(-1))[vt]
        mq = [float(np.quantile(adv, qq)) for qq in (0.75, 0.9, 0.95, 0.99)]
        for tau in TAUS:
            for delta_d in (0.5, 0.8):
                for mg in mq:
                    for n_min in n_grid:
                        grid.append((tau, n_min, mg, kappa, delta_d))
                        family[grid[-1]] = {"deferral"}
                for mg in (0.0, mq[0]):                 # light / no deferral
                    for n_min in (0.0, n_grid[0]):
                        key = (tau, n_min, mg, kappa, delta_d)
                        if key not in family:
                            grid.append(key)
                            family[key] = set()
                        family[key].add("full")
    for key in family:                                  # 'full' contains every candidate
        family[key].add("full")
    certs, grid_rows, true_cache = [], [], {}
    for n_cert in CERT_SIZES:
        cd = add_rewards(generate(n_cert // scale_n, seed=base + 20 + n_cert, hazard_intercept=B0), cfg)
        xc = sc(cd["S"])
        mu_c, sd_c = q_values(ours, xc, dev)
        pb_c = bm.proba(xc)
        nh_c = cov.counts(xc, dev) * (cd["valid"] > 0)
        qd_c = q_values(dead, xc, dev)[0]
        vc = cd["valid"] > 0
        W, Kc, names = {}, {}, {}
        for (tau, n_min, mg, kappa, delta_d) in grid:
            nm = f"tau={tau:g}|n_min={n_min:g}|margin={mg:.4f}|kappa={kappa:g}|delta={delta_d:g}"
            pi, defer = anchored_policy(mu_c, sd_c, pb_c, nh_c, kappa, tau, n_min, qd_c, delta_d,
                                        margin=mg)
            W[nm] = trajectory_weights(pi, pb_c, cd)
            Kc[nm] = ((~defer) & vc).sum(1)
            names[nm] = (tau, n_min, mg, kappa, delta_d)
        G_c = returns(cd, 1.0)
        for fam in ("deferral", "full"):
            keep = [nm for nm in W if fam in family[names[nm]]]
            for eta in ETAS:
                out = select_and_certify_weights({k: W[k] for k in keep}, G_c, delta=DELTA,
                                                 split_seed=rep, changed={k: Kc[k] for k in keep},
                                                 eta=eta)
                sel = out["selected"]
                if sel not in true_cache:
                    true_cache[sel] = true_mortality(d_fn(*names[sel]), N_TRUTH // scale_n,
                                                     seed=base + 9, hazard_intercept=B0)
                true_sel = true_cache[sel]
                deployed = true_sel if out["certified"] else m_b
                row = {"rep": rep, "n_cert": n_cert, "family": fam, "eta": eta,
                       "certified": out["certified"], "selected": sel,
                       "bound_dMort_ub_pp": out["mortality_change_ub_pp"],
                       "true_dMort_selected_pp": 100 * (true_sel - m_b),
                       "true_dMort_deployed_pp": 100 * (deployed - m_b),
                       "a2_guard": out["weight_mean_lb"], "robustness_eta": out["robustness_eta"],
                       "changed_per_stay": out["table"][sel]["mean_changed_steps"]}
                grid_rows.append(row)
                if fam == "deferral" and eta == ETA0:            # the registered protocol
                    certs.append(row)
    return {"rep": rep, "clinician_mortality": m_b, "methods": rows, "certificates": certs,
            "certificate_grid": grid_rows, "minutes": round((time.time() - t0) / 60, 1)}


def summarize(cfg, sub="simulator"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.stats import spearmanr

    out = path(cfg, "results", cfg["dataset"], sub)
    figd = path(cfg, "figures", cfg["dataset"], sub)
    reps = [json.loads(p.read_text()) for p in sorted(out.glob("rep*.json"))]
    if not reps:
        print("no simulator replicates")
        return
    M = pd.DataFrame([r for x in reps for r in x["methods"]])
    C = pd.DataFrame([c for x in reps for c in x["certificates"]])
    M.to_csv(out / "methods.csv", index=False)
    C.to_csv(out / "certificates.csv", index=False)
    agg = M.groupby("method").agg(
        true_dMort=("true_dMort_pp", "mean"), true_sd=("true_dMort_pp", "std"),
        WDR_est=("WDR_dMort_pp", "mean"), FQE_est=("FQE_dMort_pp", "mean"),
        WDR_coverage=("WDR_covers", "mean"), FQE_coverage=("FQE_covers", "mean"),
        ESS=("ESS", "mean")).round(3)
    rho = [spearmanr(g["true_dMort_pp"], g["WDR_dMort_pp"]).statistic for _, g in M.groupby("rep")]
    rho_f = [spearmanr(g["true_dMort_pp"], g["FQE_dMort_pp"]).statistic for _, g in M.groupby("rep")]
    cagg = C.groupby("n_cert").agg(
        certified_rate=("certified", "mean"),
        certified_but_worse=("true_dMort_deployed_pp", lambda x: float((x > 0).mean())),
        mean_true_gain_deployed=("true_dMort_deployed_pp", "mean"),
        mean_bound=("bound_dMort_ub_pp", "mean")).round(3)
    lines = ["# Simulator experiment — method validation only", "",
             f"{len(reps)} independent simulated datasets; clinicians' true mortality "
             f"{100 * np.mean([x['clinician_mortality'] for x in reps]):.1f} %. Δ = mortality difference "
             "to the clinicians in percentage points (negative = fewer deaths).", "",
             "## Methods: truth vs off-policy estimates (MIMIC-like test split)", "",
             agg.to_markdown(), "",
             f"Spearman correlation between true and estimated Δ across methods: WDR "
             f"{np.nanmean(rho):.2f} (range {np.nanmin(rho):.2f}–{np.nanmax(rho):.2f}), FQE "
             f"{np.nanmean(rho_f):.2f}.", "",
             "## Certificate (Theorems 1–2): validity and power by certification-set size", "",
             cagg.to_markdown(), "",
             "certified_but_worse must stay ≤ δ = 0.05 (validity); certified_rate is the power."]
    grid_reps = [x for x in reps if "certificate_grid" in x]
    if grid_reps:
        CG = pd.DataFrame([c for x in grid_reps for c in x["certificate_grid"]])
        CG.to_csv(out / "certificate_grid.csv", index=False)
        CG["worse"] = CG["certified"] & (CG["true_dMort_deployed_pp"] > 0)
        # magnitude: the certified bound (upper bound on the mortality change) must be ≥ the truth
        CG["bound_overclaims"] = CG["certified"] & (CG["bound_dMort_ub_pp"] < CG["true_dMort_selected_pp"])
        cg = CG.groupby(["family", "eta", "n_cert"]).agg(
            datasets=("rep", "nunique"),
            power_certified=("certified", "mean"),
            wrong_certified_worse=("worse", "mean"),
            bound_overclaims=("bound_overclaims", "mean"),
            mean_true_gain_when_certified_pp=("true_dMort_deployed_pp",
                                              lambda x: float(x[CG.loc[x.index, "certified"]].mean())
                                              if CG.loc[x.index, "certified"].any() else float("nan")),
            guard_fired=("a2_guard", lambda x: float((x > 1).mean())),
            changed_per_stay=("changed_per_stay", "mean")).round(3)
        cg.to_csv(out / "certificate_grid_summary.csv")
        lines += ["", "## Certificate power and validity (family × η × certification stays)", "",
                  cg.to_markdown(), "",
                  "power_certified: share of datasets with a certified policy. wrong_certified_worse: "
                  "certified a policy that is truly worse (Theorem 1 failure; must be ≤ δ = 0.05). "
                  "bound_overclaims: certified bound promises more benefit than the truth (Corollary "
                  "failure). guard_fired: the A2 falsification guard blocked the candidate. Family "
                  "'deferral' = Amendment-1 thresholds; 'full' also allows light / no deferral."]
        g = cg.loc["full"].reset_index()
        fig_, axes = plt.subplots(1, 3, figsize=(14, 4))
        for eta, gg in g.groupby("eta"):
            axes[0].plot(gg["n_cert"], gg["power_certified"], "o-", label=f"η = {eta:g}")
            axes[1].plot(gg["n_cert"], gg["wrong_certified_worse"], "o-", label=f"η = {eta:g}")
            axes[2].plot(gg["n_cert"], gg["guard_fired"], "o-", label=f"η = {eta:g}")
        axes[1].axhline(DELTA, ls="--", c="k", lw=1, label="δ = 0.05")
        for ax, t in zip(axes, ("power: share certified", "validity: certified but truly worse",
                                "A2 guard fired")):
            ax.set_xscale("log")
            ax.set_xlabel("certification stays")
            ax.set_title(t)
            ax.set_ylim(-0.03, 1.03)
        axes[0].legend(fontsize=8)
        fig_.suptitle("Simulator (method validation): certified deferral — power, validity and the "
                      "A2 guard vs data size and robustness η")
        plt.tight_layout()
        plt.savefig(figd / "certificate_power_validity.png", dpi=200)
        plt.close()
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fr = M[M["method"].str.startswith("D_tau")].copy()
    fr["tau"] = fr["method"].str.replace("D_tau", "").astype(float)
    fg = fr.groupby("tau").agg(true=("true_dMort_pp", "mean"), wdr=("WDR_dMort_pp", "mean"),
                               fqe=("FQE_dMort_pp", "mean"))
    fg.to_csv(out / "frontier.csv")
    plt.figure(figsize=(6.5, 4))
    plt.plot(fg.index, fg["true"], "o-", color="#1b7837", lw=2, label="true Δ (simulated patients)")
    plt.plot(fg.index, fg["wdr"], "s--", color="#c0392b", label="WDR estimate")
    plt.plot(fg.index, fg["fqe"], "^--", color="#2a6f97", label="FQE estimate")
    plt.axhline(0, ls=":", c="k")
    plt.xscale("log")
    plt.xlabel("τ (smaller = further from the clinicians)")
    plt.ylabel("Δ mortality vs clinicians, pp")
    plt.title("Simulator: true vs estimated frontier of D (method validation)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figd / "frontier_truth_vs_estimate.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 5))
    for k, g in M.groupby("method"):
        plt.scatter(g["true_dMort_pp"], g["WDR_dMort_pp"], s=14, label=k)
    lim = [M[["true_dMort_pp", "WDR_dMort_pp"]].min().min() - 1,
           M[["true_dMort_pp", "WDR_dMort_pp"]].max().max() + 1]
    plt.plot(lim, lim, "k:", lw=1)
    plt.xlabel("true Δ mortality, pp")
    plt.ylabel("WDR estimate, pp")
    plt.title("Simulator: off-policy estimates vs truth")
    plt.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(figd / "ope_vs_truth.png", dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--fast", action="store_true", help="tiny budgets (crash test)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config()
    sub = "simulator_fast" if args.fast else "simulator"      # crash tests never mix with results
    out = path(cfg, "results", cfg["dataset"], sub)
    if not args.worker:
        todo = [r for r in range(args.reps) if not (out / f"rep{r}.json").exists()]
        extra = ["--fast"] if args.fast else []
        for i in range(0, len(todo), args.parallel):
            if not run_workers(Path(__file__), todo[i:i + args.parallel], extra):
                sys.exit(1)
        summarize(cfg, sub)
        return
    dev = device()
    for rep in args.seeds:
        res = run_replicate(rep, cfg, dev, fast=args.fast)
        (out / f"rep{rep}.json").write_text(json.dumps(res, indent=2, default=float))
        print(f"  replicate {rep} done in {res['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
