"""
Step 14 — Cross-fitted certification of Contribution D (Amendment 2 of
docs/paper/analysis_plan_G4.md; Theorems 1–2 of docs/theory/G1_certified_deferral_theorem.md).

The MIMIC-IV development stays (train + validation) are split into two patient folds. For fold k,
every model is built from the OTHER fold only — GRU encoder, clinician model, coverage, dead-end network
and the Q-ensemble "+ A + B + C" (seeds 0–4) — and the deferral candidates are certified on fold k
(selection on half A, one certificate on half B, ≈ 6,000 stays instead of 1,518). The deployed policy
of each (fold, seed) is then evaluated ONCE on MIMIC-IV test and eICU.

Outputs (patient-level arrays stay local; summaries are aggregate)
  data/processed/<ds>/crossfit/fold<k>.npz         encoder states, π̂_b, n̂, Q_D per split (local only)
  models/<ds>/crossfit/fold<k>_*.pt                 fold models (local only)
  results/<ds>/crossfit/job<k><seed>.json, *_boot.npz   certificates and test / eICU evaluations
  results/<ds>/crossfit/{certificates.csv, evaluation.csv, summary.md}

    python pipeline/s14_crossfit.py                  # 2 folds × 5 seeds, 4 workers at a time
    python pipeline/s14_crossfit.py --fast           # crash test (subsample, tiny budgets)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.baselines import train_deadend  # noqa: E402
from rlsepsis.algos.q_learning import (  # noqa: E402
    Transitions, anchored_policy, epsilon_greedy, q_values, train_q,
)
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.eval.certify import select_and_certify_weights, trajectory_weights  # noqa: E402
from rlsepsis.eval.ope import clinician_reference, combine_seeds, evaluate, fqe, returns  # noqa: E402
from rlsepsis.io import load_split  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel, cross_fitted_proba  # noqa: E402
from rlsepsis.models.coverage import Coverage  # noqa: E402
from rlsepsis.models.encoder import encode, pretrain  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402

FOLD_SEED, HALF_SEED = 2027, 2028
ETAS, ETA_PRIMARY, DELTA = (0.01, 0.02, 0.05), 0.02, 0.05
TAUS = (1.0, 2.0, 3.0, 5.0, 10.0, 30.0)
EVAL = ("test", "eicu", "eicu_all")
BOOT_SEED = {"test": 11, "eicu": 12, "eicu_all": 13}
SEEDS = (0, 1, 2, 3, 4)


def quiet(*_a, **_k):
    pass


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


def dev_and_folds(cfg, fast):
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    dev = {k: np.concatenate([tr[k], va[k]]) for k in tr if k in va}
    n = len(dev["length"])
    perm = np.random.default_rng(FOLD_SEED).permutation(n)
    if fast:
        perm = perm[:3000]
    half = len(perm) // 2
    return dev, {1: np.sort(perm[:half]), 2: np.sort(perm[half:])}


def fold_data(cfg, k, fast):
    """Split dictionaries for fold k: models from the other fold (tr / iv), certification on fold k."""
    dev, idx = dev_and_folds(cfg, fast)
    other = np.random.default_rng(FOLD_SEED + k).permutation(idx[3 - k])
    n_iv = len(other) // 10
    D = {"tr": subset(dev, np.sort(other[n_iv:])), "iv": subset(dev, np.sort(other[:n_iv])),
         "cert": subset(dev, idx[k])}
    for s in EVAL:
        D[s] = load_split(cfg, s)
        if fast:
            D[s] = subset(D[s], np.arange(min(1500, len(D[s]["length"]))))
    return D


def prepare_fold(cfg, k, dev, fast, out_npz, model_dir):
    """Encoder, clinician model, coverage and dead-end network from the other fold only."""
    if fast:
        cfg["encoder"]["max_epochs"], cfg["behavior"]["max_epochs"] = 2, 2
        cfg["deadend"]["train_steps"] = 200
    D = fold_data(cfg, k, fast)
    set_seed(k)
    enc, _ = pretrain(D["tr"], D["iv"], cfg, dev, seed=k, log=quiet)
    torch.save(enc.state_dict(), model_dir / f"fold{k}_encoder.pt")
    Z = {s: encode(enc, D[s], dev) for s in D}
    bm = BehaviorModel(Z["tr"].shape[-1], cfg, dev, seed=k)
    bm.fit(Z["tr"], D["tr"], Z["iv"], D["iv"], log=quiet)
    pib = {s: bm.proba(Z[s]) for s in ("tr", "iv", "cert", "test")}
    for s in ("eicu", "eicu_all"):                   # eICU clinicians differ: cross-fitted on eICU
        pib[s] = cross_fitted_proba(Z[s], D[s], cfg, dev, log=quiet)
    vt = D["tr"]["valid"] > 0
    stay = np.broadcast_to(np.arange(vt.shape[0])[:, None], vt.shape)
    cov = Coverage(k=cfg["cql"]["knn_k"]).fit(Z["tr"][vt], dev, groups=stay[vt])
    nhat = {s: (cov.counts(Z[s], dev, groups=stay if s == "tr" else None)
                * (D[s]["valid"] > 0)).astype(np.float32) for s in D}
    dead = train_deadend(Transitions(Z["tr"], D["tr"], "r_terminal").to(dev), cfg, dev, seed=k,
                         log=quiet)
    torch.save(dead.state_dict(), model_dir / f"fold{k}_deadend.pt")
    qdead = {s: q_values(dead, Z[s], dev)[0].astype(np.float32) for s in D}
    arrays = {}
    for s in D:
        arrays[f"Z_{s}"] = Z[s].astype(np.float32)
        arrays[f"pib_{s}"] = pib[s].astype(np.float32)
        arrays[f"nhat_{s}"] = nhat[s]
        arrays[f"qdead_{s}"] = qdead[s]
    np.savez(out_npz, **arrays)
    print(f"  fold {k}: models from {len(D['tr']['length']):,} + {len(D['iv']['length']):,} stays, "
          f"certification fold {len(D['cert']['length']):,} stays", flush=True)


def run_job(cfg, job, dev, fast, root):
    k, seed = job // 10, job % 10
    t0 = time.time()
    if fast:
        cfg["qnet"]["train_steps"], cfg["qnet"]["eval_every"] = 400, 200
    ev = cfg["evaluation"]
    fqe_sel, fqe_eval, n_boot = (100, 200, 30) if fast else (ev["fqe_select_steps"], ev["fqe_steps"],
                                                          ev["bootstrap"])
    D = fold_data(cfg, k, fast)
    A = dict(np.load(root["data"] / f"fold{k}.npz"))
    Z = {s: A[f"Z_{s}"] for s in D}
    pib = {s: A[f"pib_{s}"] for s in D}
    nhat = {s: A[f"nhat_{s}"] for s in D}
    qdead = {s: A[f"qdead_{s}"] for s in D}
    ZX = {s: np.concatenate([Z[s], D[s]["X"]], -1) for s in D}
    set_seed(seed)

    # ---- the Q-ensemble "+ A + B + C" from the other fold ----
    spec = {"head": "factored", "ensemble": 5, "alpha_mode": "bound", "dose_aware": True,
            "alpha0": cfg["cql"]["alpha0"], "lambda_f": cfg["cql"]["lambda_fluid"],
            "lambda_v": cfg["cql"]["lambda_vaso"]}
    trans = Transitions(Z["tr"], D["tr"], "r_shaped", {"nhat": nhat["tr"], "pib": pib["tr"]}).to(dev)
    kappa0 = cfg["cql"]["kappa"]

    def select(model):
        mu, sd = q_values(model, Z["iv"], dev)
        pi = epsilon_greedy((mu - kappa0 * sd).argmax(-1), ev["epsilon"])
        _, V = fqe(ZX["iv"], D["iv"], pi, ev["gamma_eval"], dev, steps=fqe_sel, seed=seed)
        return float(V[:, 0].mean())

    model, _ = train_q(spec, trans, cfg, dev, seed=seed, select=select, log=quiet)
    torch.save(model.state_dict(), root["models"] / f"fold{k}_ours_ABC_seed{seed}.pt")

    # ---- candidates certified on fold k ----
    vt = D["tr"]["valid"] > 0
    train_n = nhat["tr"][vt]
    n_grid = [0.0, float(np.quantile(train_n, 0.5)), float(np.quantile(train_n, 0.9))]
    mu_tr, sd_tr = q_values(model, Z["tr"], dev)
    qv = {s: q_values(model, Z[s], dev) for s in ("cert",) + EVAL}
    grid = []
    for kappa in (0.0, 1.0):
        S_tr = mu_tr - kappa * sd_tr
        adv = (S_tr.max(-1) - (pib["tr"] * S_tr).sum(-1))[vt]
        for mg in (0.0, float(np.quantile(adv, 0.75)), float(np.quantile(adv, 0.95))):
            for tau in TAUS:
                for n_min in n_grid:
                    for dd in (0.5, 0.8):
                        grid.append((tau, n_min, mg, kappa, dd))

    def policy(split, tau, n_min, mg, kappa, dd):
        return anchored_policy(*qv[split], pib[split], nhat[split], kappa, tau, n_min, qdead[split],
                               dd, margin=mg)

    vc = D["cert"]["valid"] > 0
    W, K, names = {}, {}, {}
    for p in grid:
        nm = "tau={:g}|n_min={:g}|margin={:.4f}|kappa={:g}|delta={:g}".format(*p)
        pi, defer = policy("cert", *p)
        W[nm] = trajectory_weights(pi, pib["cert"], D["cert"])
        K[nm] = ((~defer) & vc).sum(1)
        names[nm] = p
    G = returns(D["cert"], 1.0)
    certs = {}
    for eta in ETAS:
        out = select_and_certify_weights(W, G, delta=DELTA, split_seed=HALF_SEED, changed=K, eta=eta)
        sel = out["selected"]
        certs[eta] = {"eta": eta, "selected": sel, "params": names[sel], "c": out["c"],
                      "certified": out["certified"], "lb_value": out["lb_value"],
                      "mortality_change_ub_pp": out["mortality_change_ub_pp"],
                      "a2_guard": out["weight_mean_lb"], "robustness_eta": out["robustness_eta"],
                      "changed_per_stay": out["table"][sel]["mean_changed_steps"],
                      "n_A": out["n_A"], "n_B": out["n_B"]}

    # ---- evaluate the deployed policy (primary η) once on MIMIC-IV test and eICU ----
    prim = certs[ETA_PRIMARY]
    boot, evals = {}, {}
    for s in EVAL:
        if prim["certified"]:
            pi_e, defer = policy(s, *prim["params"])
            defer_rate = float(defer[D[s]["valid"] > 0].mean())
        else:
            pi_e, defer_rate = pib[s], 1.0
        ref = clinician_reference(ZX[s], D[s], pib[s], ev["gamma_eval"], dev, fqe_eval, seed=seed)
        ope, aux = evaluate(ZX[s], D[s], pi_e.astype(np.float32), pib[s], ev["gamma_eval"], dev,
                            fqe_eval, n_boot=n_boot, seed=seed, boot_seed=BOOT_SEED[s], ref=ref)
        evals[s] = {k2: ope[k2] for k2 in ("rWDR", "rFQE", "dWDR", "ESS", "N", "Observed")}
        evals[s]["defer_rate"] = defer_rate
        for k2, v in aux["replicates"].items():
            boot[f"{s}__{k2}"] = v.astype(np.float32)
    np.savez(root["results"] / f"job{job}_boot.npz", **boot)
    rec = {"fold": k, "seed": seed, "certificates": {str(e): c for e, c in certs.items()},
           "deployed_certified": prim["certified"], "evaluation": evals,
           "minutes": round((time.time() - t0) / 60, 1)}
    (root["results"] / f"job{job}.json").write_text(json.dumps(rec, indent=2, default=float))
    print(f"  fold {k} seed {seed}: certified at η={ETA_PRIMARY}: {prim['certified']} "
          f"(bound {prim['mortality_change_ub_pp']:+.2f} pp, {prim['changed_per_stay']:.2f} changed "
          f"decisions / stay); {rec['minutes']} min", flush=True)


def summarize(root, T=15.0):
    jobs = [json.loads(p.read_text()) for p in sorted(root["results"].glob("job*.json"))]
    if not jobs:
        print("no cross-fit jobs")
        return
    C = pd.DataFrame([{"fold": j["fold"], "seed": j["seed"], **c}
                      for j in jobs for c in j["certificates"].values()])
    C.drop(columns=["params"]).to_csv(root["results"] / "certificates.csv", index=False)
    lines = ["# Cross-fitted certification (Amendment 2)", "",
             f"{len(jobs)} (fold, seed) pairs; certification halves of ≈ "
             f"{int(C['n_B'].mean()):,} stays.", "",
             "## C1 — certificates", "",
             C.groupby("eta").agg(certified=("certified", "sum"), pairs=("certified", "size"),
                                  mean_bound_pp=("mortality_change_ub_pp", "mean"),
                                  best_bound_pp=("mortality_change_ub_pp", "min"),
                                  guard_fired=("a2_guard", lambda x: int((x > 1).sum())),
                                  changed_per_stay=("changed_per_stay", "mean")).round(3).to_markdown(),
             ""]
    rows = []
    for s in EVAL:
        for key in ("rWDR", "rFQE"):
            pts, reps = [], []
            for j in jobs:
                f = root["results"] / f"job{j['fold']}{j['seed']}_boot.npz"
                z = np.load(f)
                if f"{s}__{key}" in z.files:
                    pts.append(j["evaluation"][s][key])
                    reps.append(z[f"{s}__{key}"])
            if pts and len({len(r) for r in reps}) == 1:
                c = combine_seeds(pts, np.stack(reps))
                rows.append({"split": s, "estimator": key[1:],
                             "dMort_pp": -100 * c["mean"] / (2 * T),
                             "lo_pp": -100 * c["hi"] / (2 * T), "hi_pp": -100 * c["lo"] / (2 * T),
                             "P_better": c["p_better"], "replicates": c["K"]})
    E = pd.DataFrame(rows)
    E["non_inferior(+1pp)"] = E["hi_pp"] < 1.0
    E["superior"] = E["hi_pp"] < 0.0
    E.to_csv(root["results"] / "evaluation.csv", index=False)
    lines += ["## C2 / C3 — deployed policies vs the clinicians (Δ mortality, pp; 95 % CI over patients "
              "and the (fold, seed) pairs)", "", E.round(3).to_markdown(index=False)]
    (root["results"] / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config()
    ds = cfg["dataset"]
    sub = "crossfit_fast" if args.fast else "crossfit"
    root = {"data": path(cfg, "processed", ds, sub), "models": path(cfg, "models", ds, sub),
            "results": path(cfg, "results", ds, sub)}
    dev = device()
    if args.worker:
        for job in args.seeds:
            run_job(cfg, job, dev, args.fast, root)
        return
    for k in (1, 2):
        if not (root["data"] / f"fold{k}.npz").exists():
            prepare_fold(cfg, k, dev, args.fast, root["data"] / f"fold{k}.npz", root["models"])
    seeds = SEEDS[:2] if args.fast else SEEDS
    todo = [10 * k + s for k in (1, 2) for s in seeds
            if not (root["results"] / f"job{10 * k + s}.json").exists()]
    extra = ["--fast"] if args.fast else []
    for i in range(0, len(todo), args.parallel):
        if not run_workers(Path(__file__), todo[i:i + args.parallel], extra):
            sys.exit(1)
    summarize(root)


if __name__ == "__main__":
    main()
