"""
Step 21 — Re-evaluation of every policy with the corrected clinician model (sensitivity analysis of runs
3–4; the authors decide whether it replaces the main tables).

s17 showed that the clinician model used so far (V0: GRU state only, floor 1e-3) is under-confident on
repeating the previous dose (38.4 % predicted vs 56.6 % observed). Every off-policy estimate of runs 3–4
used it as the behaviour policy. This step repeats the evaluation of s08 with V5 (s17: GRU state +
previous dose + current features + mask; ensemble of 5 trained on the MIMIC-IV training split) for
MIMIC-IV test, and the same inputs with 5-fold cross-fitting (V4 architecture) for eICU — and changes
NOTHING else: the same saved policies, estimators, seeds, bootstrap seeds and paired references.

D policies keep their definition (anchored to the old model). At their deferred decisions the clinician
acts, so there the evaluated policy is π̂_b(V5) (ratio 1); the deferral mask is recomputed exactly from
the saved "+ A + B + C" Q-ensembles and each seed's selected settings (it reproduces the saved policies
to 2e-4). The certified method deployed the clinicians' policy in every seed, so it is π̂_b(V5).

Outputs: data/<ds>/pib_v5/pib_<split>.npy (local), results/<ds>/evaluation_v5/ (same layout as s08).

    python pipeline/s21_ope_v5.py            # 5 workers (one per seed), like s08
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rlsepsis.algos.q_learning import anchored_policy, epsilon_greedy, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path  # noqa: E402
from rlsepsis.eval.ope import clinician_reference, evaluate, subset_estimates  # noqa: E402
from rlsepsis.eval.safety import discordance, safety_metrics  # noqa: E402
from rlsepsis.io import load_split, load_Z, states  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel, cross_fitted_proba  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402
import s08_evaluate as s08  # noqa: E402
from s07_train_policies import METHODS  # noqa: E402

D_KEYS = lambda k: k == "ours_full" or k.startswith("frontier_tau")   # noqa: E731


def v5_inputs(Z, d):
    return np.concatenate([Z, d["PREV"], np.clip(d["X"], -10, 10), d["M"]], -1).astype(np.float32)


def v5_cfg(cfg):
    c = copy.deepcopy(cfg)
    c["behavior"].update({"hidden": 256, "layers": 3, "prob_floor": 1e-6})
    return c


def build_pib_v5(cfg, dev, out_dir):
    """V5 for MIMIC-IV test (the s17 members, trained on the training split); cross-fitted on eICU."""
    ds = cfg["dataset"]
    cb = v5_cfg(cfg)
    if not (out_dir / "pib_test.npy").exists():
        te = load_split(cfg, "test")
        S = v5_inputs(load_Z(cfg, "test"), te)
        probs = []
        for m_seed in range(5):
            m = BehaviorModel(S.shape[-1], cb, dev, seed=m_seed)
            m.load_state_dict(torch.load(path(cfg, "models", ds, "behavior_study") / f"V5_member{m_seed}.pt",
                                         map_location=dev, weights_only=False))
            probs.append(m.proba(S))
        np.save(out_dir / "pib_test.npy", np.mean(probs, 0).astype(np.float32))
        print("  π̂_b (V5) for MIMIC-IV test", flush=True)
    for s in ("eicu", "eicu_all"):
        if not (out_dir / f"pib_{s}.npy").exists():
            d = load_split(cfg, s)
            P = cross_fitted_proba(v5_inputs(load_Z(cfg, s), d), d, cb, dev, log=lambda *_: None)
            np.save(out_dir / f"pib_{s}.npy", P.astype(np.float32))
            print(f"  π̂_b (V5 inputs, cross-fitted) for {s}", flush=True)


def d_defer_masks(cfg, key, seed, dev, Zs, pib_old, nhat, qdead):
    """Exact deferral mask of a D policy (anchored to the old clinician model) per split."""
    ds = cfg["dataset"]
    q = cfg["qnet"]
    log = json.loads((path(cfg, "results", ds, "policies") / key / f"seed{seed}.json").read_text(encoding="utf-8"))
    m = QEnsemble(5, next(iter(Zs.values())).shape[-1], head="factored", interaction=True,
                  hidden=q["hidden"], layers=q["layers"]).to(dev)
    m.load_state_dict(torch.load(path(cfg, "models", ds, "policies", "ours_ABC") / f"seed{seed}.pt",
                                 map_location=dev))
    m.eval()
    out = {}
    for s, Z in Zs.items():
        _, defer = anchored_policy(*q_values(m, Z, dev), pib_old[s], nhat[s], log["kappa"], log["tau"],
                                   log["n_min"], qdead[s], log["delta"])
        out[s] = defer
    return out


def worker(cfg, seed, dev):
    ds = cfg["dataset"]
    ev = cfg["evaluation"]
    g_eval = ev["gamma_eval"]
    proc = path(cfg, "processed", ds)
    pol_dir = path(cfg, "results", ds, "policies")
    ev_dir = path(cfg, "results", ds, "evaluation_v5")
    run_dir = path(cfg, "results", ds, "evaluation_v5", "runs")
    splits = s08.SPLITS
    data = {s: load_split(cfg, s) for s in splits}
    S_fqe = states(cfg, data, "ZX")
    Zs = {s: load_Z(cfg, s) for s in splits}
    pib = {s: np.load(path(cfg, "processed", ds, "pib_v5") / f"pib_{s}.npy") for s in splits}
    pib_old = {s: np.load(proc / f"pib_{s}.npy") for s in splits}
    nhat = {s: np.load(proc / f"nhat_{s}.npy") for s in splits}
    qdead = {s: np.load(proc / f"qdead_{s}.npy") for s in splits}
    groups = {s: s08.subgroup_masks(pd.read_csv(proc / f"meta_{s}.csv"), s) for s in splits}

    ref = {}
    for s in splits:
        f = ev_dir / f"reference_{s}_seed{seed}.npz"
        if not f.exists():
            np.savez(f, **clinician_reference(S_fqe[s], data[s], pib[s], g_eval, dev, ev["fqe_steps"], seed=seed))
        ref[s] = dict(np.load(f))

    for key, m in METHODS.items():
        files = {int(f.stem.replace("seed", "")): f for f in (pol_dir / key).glob("seed*.npz")}
        if m["kind"] in s08.SINGLE_POLICY and 0 in files:
            f = files[0]
        elif seed in files:
            f = files[seed]
        else:
            continue
        pol = np.load(f)
        defer = d_defer_masks(cfg, key, seed, dev, Zs, pib_old, nhat, qdead) if D_KEYS(key) else None
        for split in splits:
            if split == "eicu_all" and key not in s08.EICU_ALL_METHODS:
                continue
            out = run_dir / f"{key}_seed{seed}_{split}.json"
            if out.exists():
                continue
            d = data[split]
            a = pol[f"act_{split}"]
            if key in ("clinicians", "ours_cert"):
                pi_e = pib[split]                     # the clinicians' policy (ours_cert deployed it)
            elif f"pi_{split}" in pol.files:
                pi_e = pol[f"pi_{split}"].astype(np.float32)
                pi_e /= pi_e.sum(-1, keepdims=True)
                if defer is not None:                 # deferred decisions: the clinician acts
                    pi_e = np.where(defer[split][..., None], pib[split], pi_e).astype(np.float32)
            else:
                pi_e = epsilon_greedy(a, ev["epsilon"])
            ope, aux = evaluate(S_fqe[split], d, pi_e, pib[split], g_eval, dev, ev["fqe_steps"],
                                n_boot=ev["bootstrap"], seed=seed, boot_seed=s08.BOOT_SEED[split], ref=ref[split])
            saf = safety_metrics(pi_e, a, pib[split], qdead[split], d, aux["V0"], cfg, cfg["deadend"]["delta"])
            disc = discordance(a, d)
            curve = disc.pop("curve", None)
            if curve is not None:
                curve.assign(method=key, seed=seed, split=split).to_csv(
                    run_dir / f"{key}_seed{seed}_{split}_curve.csv", index=False)
            nb = ev["bootstrap"] if key in s08.SUBGROUP_CI_METHODS else 0
            sub = {g: subset_estimates(aux, d, mask, g_eval, ref=ref[split], n_boot=nb,
                                       boot_seed=s08.BOOT_SEED[split])
                   for g, mask in groups[split].items()}
            sub = {g: v for g, v in sub.items() if v is not None}
            boot = {f"all__{k}": v.astype(np.float32) for k, v in aux["replicates"].items()}
            for g, v in sub.items():
                for k, arr in v.pop("_replicates", {}).items():
                    boot[f"sub__{g}__{k}"] = arr.astype(np.float32)
            np.savez(run_dir / f"{key}_seed{seed}_{split}_boot.npz", **boot)
            row = {"method": key, "label": m["label"], "group": m["group"], "seed": seed,
                   "train_seed": int(f.stem.replace("seed", "")), "split": split,
                   **ope, **saf, **disc, "subgroups": sub}
            out.write_text(json.dumps(row, indent=2, default=float))
            print(f"  {m['label']:<40} seed {seed} {split:<8} Δ vs π̂_b(V5) {ope['rWDR']:+5.2f} "
                  f"[{ope['rWDR_lo']:+5.2f}, {ope['rWDR_hi']:+5.2f}]  ESS {ope['ESS']:8.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config()
    dev = device()
    if args.worker:
        for seed in args.seeds:
            worker(cfg, seed, dev)
        return
    build_pib_v5(cfg, dev, path(cfg, "processed", cfg["dataset"], "pib_v5"))
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    if not run_workers(Path(__file__), seeds):
        sys.exit(1)
    s08.summarize(cfg, ev_dir=path(cfg, "results", cfg["dataset"], "evaluation_v5"))


if __name__ == "__main__":
    main()
