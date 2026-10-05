"""
Step 15 — Cross-fitted certification with the A2 guard applied during selection (Amendment 3 of
docs/paper/analysis_plan_G4.md; post hoc: registered after Amendment 2's fold-1 results, before this
step was run).

In Amendment 2 (s14) selection on half A took the candidate with the largest lower bound. In every fold-1
job that was a candidate without deferral (τ = 1, n_min = 0, margin = 0; ≈ 11 changed decisions per stay)
whose weights exploit the clinician model's error, and the A2 guard blocked it on half B. Theorems 1–2
hold for ANY selection rule on half A, so this step excludes, during selection, every (candidate,
truncation c) whose half-A guard — the 95 % lower bound of E[min(ŵ (1 + η)^−K, c)] — exceeds 1, and
selects the largest half-A lower bound among the rest. If nothing is eligible, the clinicians' policy is
deployed. Everything else — folds, fold models (reused from s14, not retrained), the 216 candidates,
halves, δ, η, the one-time evaluation on MIMIC-IV test and eICU — is identical to Amendment 2.

    python pipeline/s15_crossfit_guarded.py --parallel 2      # after s14 has finished
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.q_learning import anchored_policy, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.eval.certify import (  # noqa: E402
    improvement_lb, robustness_value, split_halves, trajectory_weights, weight_mean_check,
)
from rlsepsis.eval.ope import clinician_reference, evaluate, returns  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402

_spec = importlib.util.spec_from_file_location("s14", Path(__file__).with_name("s14_crossfit.py"))
s14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s14)                    # constants and helpers of Amendment 2, unchanged

C_GRID = (1.5, 2, 3, 5, 10, 20, 50)
G_MIN, G_MAX = -15.0, 15.0


def select_guarded(W, G, K, eta, delta=s14.DELTA, split_seed=s14.HALF_SEED):
    """Selection on half A among (candidate, c) that pass the half-A guard; one certificate on half B."""
    A, B = split_halves(len(G), split_seed)
    best, n_eligible = None, 0
    for name, w in W.items():
        for c in C_GRID:
            if weight_mean_check(w[A], c, delta, K[name][A], eta) > 1.0:
                continue
            n_eligible += 1
            lb = improvement_lb(w[A], G[A], c, delta, G_MIN, G_MAX, "betting", K[name][A], eta)[0]
            if best is None or lb > best[0]:
                best = (lb, name, c)
    out = {"eta": eta, "n_eligible_pairs": n_eligible, "n_pairs": len(W) * len(C_GRID),
           "n_A": int(len(A)), "n_B": int(len(B))}
    if best is None:
        return {**out, "selected": None, "c": None, "certified": False, "lb_A": float("nan"),
                "lb_value": float("nan"), "mortality_change_ub_pp": float("nan"),
                "a2_guard": float("nan"), "robustness_eta": float("nan"),
                "changed_per_stay": float("nan")}
    lb_a, name, c = best
    w, k = W[name], K[name]
    lb_b = improvement_lb(w[B], G[B], c, delta, G_MIN, G_MAX, "betting", k[B], eta)[0]
    guard_b = weight_mean_check(w[B], c, delta, k[B], eta)
    return {**out, "selected": name, "c": c, "lb_A": lb_a, "lb_value": lb_b,
            "mortality_change_ub_pp": -100.0 * lb_b / (G_MAX - G_MIN),
            "certified": bool(lb_b >= 0.0 and guard_b <= 1.0), "a2_guard": guard_b,
            "robustness_eta": robustness_value(w[B], G[B], k[B], c, delta, G_MIN, G_MAX, "betting"),
            "changed_per_stay": float(np.mean(k))}


def run_job(cfg, job, dev, root, s14_root):
    k, seed = job // 10, job % 10
    t0 = time.time()
    ev = cfg["evaluation"]
    D = s14.fold_data(cfg, k, False)
    A = dict(np.load(s14_root["data"] / f"fold{k}.npz"))
    Z = {s: A[f"Z_{s}"] for s in D}
    pib = {s: A[f"pib_{s}"] for s in D}
    nhat = {s: A[f"nhat_{s}"] for s in D}
    qdead = {s: A[f"qdead_{s}"] for s in D}
    ZX = {s: np.concatenate([Z[s], D[s]["X"]], -1) for s in D}
    set_seed(seed)

    q = cfg["qnet"]
    model = QEnsemble(5, Z["tr"].shape[-1], head="factored", interaction=True, hidden=q["hidden"],
                      layers=q["layers"]).to(dev)
    model.load_state_dict(torch.load(s14_root["models"] / f"fold{k}_ours_ABC_seed{seed}.pt",
                                     map_location=dev))
    model.eval()

    # ---- the 216 candidates, built exactly as in s14 ----
    vt = D["tr"]["valid"] > 0
    train_n = nhat["tr"][vt]
    n_grid = [0.0, float(np.quantile(train_n, 0.5)), float(np.quantile(train_n, 0.9))]
    mu_tr, sd_tr = q_values(model, Z["tr"], dev)
    qv = {s: q_values(model, Z[s], dev) for s in ("cert",) + s14.EVAL}
    grid = []
    for kappa in (0.0, 1.0):
        S_tr = mu_tr - kappa * sd_tr
        adv = (S_tr.max(-1) - (pib["tr"] * S_tr).sum(-1))[vt]
        for mg in (0.0, float(np.quantile(adv, 0.75)), float(np.quantile(adv, 0.95))):
            for tau in s14.TAUS:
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
    for eta in s14.ETAS:
        r = select_guarded(W, G, K, eta)
        r["params"] = names[r["selected"]] if r["selected"] else None
        certs[eta] = r

    # ---- evaluate the deployed policy (primary η) once on MIMIC-IV test and eICU ----
    prim = certs[s14.ETA_PRIMARY]
    boot, evals = {}, {}
    for s in s14.EVAL:
        if prim["certified"]:
            pi_e, defer = policy(s, *prim["params"])
            defer_rate = float(defer[D[s]["valid"] > 0].mean())
        else:
            pi_e, defer_rate = pib[s], 1.0
        ref = clinician_reference(ZX[s], D[s], pib[s], ev["gamma_eval"], dev, ev["fqe_steps"], seed=seed)
        ope, aux = evaluate(ZX[s], D[s], pi_e.astype(np.float32), pib[s], ev["gamma_eval"], dev,
                            ev["fqe_steps"], n_boot=ev["bootstrap"], seed=seed,
                            boot_seed=s14.BOOT_SEED[s], ref=ref)
        evals[s] = {k2: ope[k2] for k2 in ("rWDR", "rFQE", "dWDR", "ESS", "N", "Observed")}
        evals[s]["defer_rate"] = defer_rate
        for k2, v in aux["replicates"].items():
            boot[f"{s}__{k2}"] = v.astype(np.float32)
    np.savez(root["results"] / f"job{job}_boot.npz", **boot)
    rec = {"fold": k, "seed": seed, "certificates": {str(e): c for e, c in certs.items()},
           "deployed_certified": prim["certified"], "evaluation": evals,
           "minutes": round((time.time() - t0) / 60, 1)}
    (root["results"] / f"job{job}.json").write_text(json.dumps(rec, indent=2, default=float))
    print(f"  fold {k} seed {seed}: eligible pairs at η={s14.ETA_PRIMARY}: {prim['n_eligible_pairs']}"
          f"/{prim['n_pairs']}; certified: {prim['certified']} (bound "
          f"{prim['mortality_change_ub_pp']:+.2f} pp, {prim['changed_per_stay']:.2f} changed decisions "
          f"/ stay); {rec['minutes']} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config()
    ds = cfg["dataset"]
    s14_root = {"data": path(cfg, "processed", ds, "crossfit"), "models": path(cfg, "models", ds, "crossfit")}
    root = {"results": path(cfg, "results", ds, "crossfit_guarded")}
    dev = device()
    if args.worker:
        for job in args.seeds:
            run_job(cfg, job, dev, root, s14_root)
        return
    jobs = [10 * k + s for k in (1, 2) for s in s14.SEEDS]
    missing = [j for j in jobs if not (s14_root["models"] / f"fold{j // 10}_ours_ABC_seed{j % 10}.pt").exists()]
    if missing:
        sys.exit(f"s14 models missing for jobs {missing}: run s14 first")
    todo = [j for j in jobs if not (root["results"] / f"job{j}.json").exists()]
    for i in range(0, len(todo), args.parallel):
        if not run_workers(Path(__file__), todo[i:i + args.parallel], []):
            sys.exit(1)
    s14.summarize(root)
    f = root["results"] / "summary.md"
    f.write_text(f.read_text(encoding="utf-8").replace(
        "# Cross-fitted certification (Amendment 2)",
        "# Cross-fitted certification, guard applied in selection (Amendment 3, post hoc)"), encoding="utf-8")


if __name__ == "__main__":
    main()
