"""
Step 18 — Final protocol (Amendment 4 of docs/paper/analysis_plan_G4.md): cross-fitted certification
with the improved clinician model and the final certification rule. Confirmatory.

Identical to Amendment 2 (pipeline/s14_crossfit.py) except:
  1. clinician model = V5 of s17: ensemble of 5 MLPs (256 units, 3 layers) on [z, previous fluid and
     vasopressor bins, current features clipped to ±10, measurement mask], floor 1e-6 (eICU, evaluation
     only: 5-fold cross-fitted, same inputs, single network);
  2. final rule (select_and_certify_final): the A2 guard at c = 50 in selection (half A) and in
     certification (half B);
  3. fresh patient folds: fold seed 2031, half seed 2032.

    python pipeline/s18_final_certification.py --fast --parallel 2   # crash test (subsample)
    python pipeline/s18_final_certification.py --parallel 4          # the registered run
"""

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.baselines import train_deadend  # noqa: E402
from rlsepsis.algos.q_learning import Transitions, anchored_policy, epsilon_greedy, q_values, train_q  # noqa: E402
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.eval.certify import select_and_certify_final, trajectory_weights  # noqa: E402
from rlsepsis.eval.ope import clinician_reference, evaluate, fqe, returns  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel, cross_fitted_proba  # noqa: E402
from rlsepsis.models.coverage import Coverage  # noqa: E402
from rlsepsis.models.encoder import encode, pretrain  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402

_spec = importlib.util.spec_from_file_location("s14", Path(__file__).with_name("s14_crossfit.py"))
s14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s14)
s14.FOLD_SEED = 2031                      # fresh folds (Amendment 4); used by s14.dev_and_folds / fold_data
HALF_SEED = 2032
N_MEMBERS = 5


def quiet(*_a, **_k):
    pass


def bm_inputs(Z, d):
    """Clinician-model input of V5: z, previous dose, current features (clipped), measurement mask."""
    return np.concatenate([Z, d["PREV"], np.clip(d["X"], -10, 10), d["M"]], -1).astype(np.float32)


def bm_cfg(cfg):
    c = copy.deepcopy(cfg)
    c["behavior"].update({"hidden": 256, "layers": 3, "prob_floor": 1e-6})
    return c


def prepare_fold(cfg, k, dev, fast, out_npz, model_dir):
    """Encoder, V5 clinician model, coverage and dead-end network from the other fold only."""
    if fast:
        cfg["encoder"]["max_epochs"], cfg["behavior"]["max_epochs"] = 2, 2
        cfg["deadend"]["train_steps"] = 200
    D = s14.fold_data(cfg, k, fast)
    set_seed(k)
    enc, _ = pretrain(D["tr"], D["iv"], cfg, dev, seed=k, log=quiet)
    torch.save(enc.state_dict(), model_dir / f"fold{k}_encoder.pt")
    Z = {s: encode(enc, D[s], dev) for s in D}
    S = {s: bm_inputs(Z[s], D[s]) for s in D}
    cb = bm_cfg(cfg)
    members = []
    for m_seed in range(N_MEMBERS):
        set_seed(100 * k + m_seed)
        m = BehaviorModel(S["tr"].shape[-1], cb, dev, seed=100 * k + m_seed)
        m.fit(S["tr"], D["tr"], S["iv"], D["iv"], log=quiet)
        torch.save(m.state_dict(), model_dir / f"fold{k}_behavior_member{m_seed}.pt")
        members.append(m)
    pib = {s: np.mean([m.proba(S[s]) for m in members], 0).astype(np.float32)
           for s in ("tr", "iv", "cert", "test")}
    for s in ("eicu", "eicu_all"):                   # eICU clinicians differ: cross-fitted on eICU
        pib[s] = cross_fitted_proba(S[s], D[s], cb, dev, log=quiet)
    vt = D["tr"]["valid"] > 0
    stay = np.broadcast_to(np.arange(vt.shape[0])[:, None], vt.shape)
    cov = Coverage(k=cfg["cql"]["knn_k"]).fit(Z["tr"][vt], dev, groups=stay[vt])
    nhat = {s: (cov.counts(Z[s], dev, groups=stay if s == "tr" else None)
                * (D[s]["valid"] > 0)).astype(np.float32) for s in D}
    dead = train_deadend(Transitions(Z["tr"], D["tr"], "r_terminal").to(dev), cfg, dev, seed=k, log=quiet)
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
    D = s14.fold_data(cfg, k, fast)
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

    # ---- the 216 candidates (as in Amendments 2–3), certified with the final rule ----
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
        r = select_and_certify_final(W, G, K, eta, delta=s14.DELTA, split_seed=HALF_SEED)
        r["params"] = names[r["selected"]] if r["selected"] else None
        r["a2_guard"] = r["guard_B"]                 # name used by s14.summarize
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
        ref = clinician_reference(ZX[s], D[s], pib[s], ev["gamma_eval"], dev, fqe_eval, seed=seed)
        ope, aux = evaluate(ZX[s], D[s], pi_e.astype(np.float32), pib[s], ev["gamma_eval"], dev,
                            fqe_eval, n_boot=n_boot, seed=seed, boot_seed=s14.BOOT_SEED[s], ref=ref)
        evals[s] = {k2: ope[k2] for k2 in ("rWDR", "rFQE", "dWDR", "ESS", "N", "Observed")}
        evals[s]["defer_rate"] = defer_rate
        for k2, v in aux["replicates"].items():
            boot[f"{s}__{k2}"] = v.astype(np.float32)
    np.savez(root["results"] / f"job{job}_boot.npz", **boot)
    rec = {"fold": k, "seed": seed, "certificates": {str(e): c for e, c in certs.items()},
           "deployed_certified": prim["certified"], "evaluation": evals,
           "minutes": round((time.time() - t0) / 60, 1)}
    (root["results"] / f"job{job}.json").write_text(json.dumps(rec, indent=2, default=float))
    print(f"  fold {k} seed {seed}: eligible {prim['n_eligible']}/{prim['n_candidates']} at "
          f"η={s14.ETA_PRIMARY}; certified: {prim['certified']} (bound "
          f"{prim['mortality_change_ub_pp']:+.2f} pp, η* {prim['robustness_eta']:.3f}, η_L "
          f"{prim['eta_L_B']:.4f}, {prim['changed_per_stay']:.2f} changed decisions / stay); "
          f"{rec['minutes']} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config()
    ds = cfg["dataset"]
    sub = "crossfit_final_fast" if args.fast else "crossfit_final"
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
    seeds = s14.SEEDS[:2] if args.fast else s14.SEEDS
    todo = [10 * k + s for k in (1, 2) for s in seeds
            if not (root["results"] / f"job{10 * k + s}.json").exists()]
    extra = ["--fast"] if args.fast else []
    for i in range(0, len(todo), args.parallel):
        if not run_workers(Path(__file__), todo[i:i + args.parallel], extra):
            sys.exit(1)
    s14.summarize(root)
    f = root["results"] / "summary.md"
    f.write_text(f.read_text(encoding="utf-8").replace(
        "# Cross-fitted certification (Amendment 2)",
        "# Final protocol (Amendment 4): improved clinician model, final rule, fresh folds"),
        encoding="utf-8")


if __name__ == "__main__":
    main()
