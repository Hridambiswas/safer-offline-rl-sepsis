"""
Step 17 — Which clinician model? A study of the behaviour model π̂_b (issue found by s16).

The cross-fitted certificates failed because the clinician model errs by ≥ 7 % per decision on the
doses a policy favours (s16, Corollary 6). A likely cause: the model sees only the 64-dimensional GRU
state z, which is trained to predict vital signs, not doses. Clinicians repeat their previous dose at
56.6 % of decisions, but the model gives repeating only 38.8 % on average — it is under-confident on the
most common decision, and a global temperature cannot fix that.

Variants (all: MLP; early stopping and temperature scaling on a 10 % slice of the training stays, so
the validation split is used only for the comparison):
  V0  z only, probability floor 1e-3                       (the model used so far)
  V1  z only, floor 1e-6
  V2  z + previous dose (one-hot fluid and vasopressor bins), floor 1e-6
  V3  z + previous dose + current features X (clipped ±10) + measurement mask M, floor 1e-6
  V4  V3 with 256 hidden units and 3 layers
  V5  ensemble of 5 × the better of V3 / V4 (arithmetic mean of the members' probabilities)

PRE-SPECIFIED CHOICE: the variant with the lowest validation negative log-likelihood of the clinicians'
doses (ties within 0.005 → the simpler one). No outcomes and no candidate policies enter the choice.
Reported descriptively (not used for the choice): accuracy, expected calibration error, calibration of
"repeat the previous dose", and the outcome-free A2 guard on validation for two reference policies of D
(Amendment-2's non-deferring candidate and a deferring one), inverted over η (η_L, Corollary 6).

Data: MIMIC-IV training split (fit) and validation split (evaluate). Model weights stay local.

    python pipeline/s17_behavior_study.py
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.q_learning import anchored_policy, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.eval.certify import trajectory_weights, weight_mean_check  # noqa: E402
from rlsepsis.io import load_split, load_Z  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402

ETA_GRID = np.round(np.arange(0.0, 0.2001, 0.0025), 4)
C_GUARD, DELTA = 50.0, 0.05


def inputs(kind, Z, d):
    """Per-step input of the clinician model."""
    prev = d["PREV"]
    if kind == "z":
        return Z
    if kind == "z+prev":
        return np.concatenate([Z, prev], -1).astype(np.float32)
    X = np.clip(d["X"], -10, 10)
    return np.concatenate([Z, prev, X, d["M"]], -1).astype(np.float32)


def nll_acc_ece(P, d, n_bins=15):
    v = d["valid"] > 0
    p, a = P[v], d["a"][v]
    pt = p[np.arange(len(a)), a]
    top = p.argmax(1)
    conf = p.max(1)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((top[m] == a[m]).mean() - conf[m].mean())
    return float(-np.log(np.maximum(pt, 1e-12)).mean()), float((top == a).mean()), float(ece)


def repeat_calibration(P, d):
    v = d["valid"] > 0
    fp, vp = d["PREV"][..., :5].argmax(-1), d["PREV"][..., 5:].argmax(-1)
    rep = vp * 5 + fp                                   # action index a = v * 5 + f
    p_rep = np.take_along_axis(P, rep[..., None], -1)[..., 0]
    same = (d["a"] == rep)
    return float(p_rep[v].mean()), float(same[v].mean())


def eta_lower(w, K):
    for eta in ETA_GRID:
        if weight_mean_check(w, C_GUARD, DELTA, K, eta) <= 1.0:
            return float(eta)
    return float("inf")


def guard_diagnostic(P, d, qv, nhat, qdead, adv_q95):
    """η_L on validation for two reference policies of D (outcome-free)."""
    out = {}
    vc = d["valid"] > 0
    for name, (kappa, tau, n_min, mg, dd) in {
            "nodefer_tau1": (0.0, 1.0, 0.0, 0.0, 0.8),
            "defer_tau1_q95": (1.0, 1.0, 0.0, adv_q95, 0.5)}.items():
        pi, defer = anchored_policy(*qv, P, nhat, kappa, tau, n_min, qdead, dd, margin=mg)
        w = trajectory_weights(pi, P, d)
        K = ((~defer) & vc).sum(1)
        out[f"eta_L_{name}"] = eta_lower(w, K)
        out[f"changed_per_stay_{name}"] = float(K.mean())
    return out


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


def main():
    cfg = load_config()
    dev = device()
    tr_all, va = load_split(cfg, "train"), load_split(cfg, "val")
    Ztr_all, Zva = load_Z(cfg, "train"), load_Z(cfg, "val")
    perm = np.random.default_rng(17).permutation(len(tr_all["length"]))
    n_es = len(perm) // 10
    es_idx, fit_idx = np.sort(perm[:n_es]), np.sort(perm[n_es:])
    tr, es = subset(tr_all, fit_idx), subset(tr_all, es_idx)
    Ztr, Zes = Ztr_all[fit_idx], Ztr_all[es_idx]
    ds = cfg["dataset"]
    out_dir = path(cfg, "results", ds, "behavior_study")
    model_dir = path(cfg, "models", ds, "behavior_study")

    # reference Q-ensemble for the outcome-free guard diagnostic (main-pipeline "+ A + B + C", seed 0)
    q = cfg["qnet"]
    qm = QEnsemble(5, Ztr.shape[-1], head="factored", interaction=True, hidden=q["hidden"],
                   layers=q["layers"]).to(dev)
    qm.load_state_dict(torch.load(path(cfg, "models", ds, "policies", "ours_ABC", "seed0.pt"),
                                  map_location=dev))
    qm.eval()
    qv = q_values(qm, Zva, dev)
    nhat_va = np.load(path(cfg, "processed", ds, "nhat_val.npy"))
    qdead_va = np.load(path(cfg, "processed", ds, "qdead_val.npy"))
    mu_tr, sd_tr = q_values(qm, Ztr_all, dev)

    h0 = cfg["behavior"]["hidden"]
    variants = {
        "V0": {"input": "z", "floor": 1e-3, "hidden": h0, "layers": 2, "ensemble": 1},
        "V1": {"input": "z", "floor": 1e-6, "hidden": h0, "layers": 2, "ensemble": 1},
        "V2": {"input": "z+prev", "floor": 1e-6, "hidden": h0, "layers": 2, "ensemble": 1},
        "V3": {"input": "z+prev+X+M", "floor": 1e-6, "hidden": h0, "layers": 2, "ensemble": 1},
        "V4": {"input": "z+prev+X+M", "floor": 1e-6, "hidden": 256, "layers": 3, "ensemble": 1},
    }
    rows, probs, cfgs = [], {}, {}
    for name, spec in variants.items():
        t0 = time.time()
        b = copy.deepcopy(cfg)
        b["behavior"]["prob_floor"] = spec["floor"]
        b["behavior"]["hidden"], b["behavior"]["layers"] = spec["hidden"], spec["layers"]
        Str, Ses, Sva = (inputs(spec["input"], Ztr, tr), inputs(spec["input"], Zes, es),
                         inputs(spec["input"], Zva, va))
        set_seed(0)
        m = BehaviorModel(Str.shape[-1], b, dev, seed=0)
        f = model_dir / f"{name}.pt"
        if f.exists():                                     # resume: reuse a model fitted earlier
            m.load_state_dict(torch.load(f, map_location=dev, weights_only=False))
            fit = {"temperature": m.temperature}
        else:
            fit = m.fit(Str, tr, Ses, es, log=lambda *_: None)
            torch.save(m.state_dict(), f)
        P = m.proba(Sva)
        probs[name], cfgs[name] = P, (spec, b)
        rows.append({"variant": name, **spec, "temperature": fit["temperature"],
                     "minutes": round((time.time() - t0) / 60, 1)})
        print(f"  {name} fitted ({rows[-1]['minutes']} min)", flush=True)

    # V5: ensemble of 5 seeds of the better of V3 / V4 (by validation NLL), re-calibrated
    nll = {k: nll_acc_ece(probs[k], va)[0] for k in ("V3", "V4")}
    base = min(nll, key=nll.get)
    spec, b = cfgs[base]
    Str, Ses, Sva = (inputs(spec["input"], Ztr, tr), inputs(spec["input"], Zes, es),
                     inputs(spec["input"], Zva, va))
    t0 = time.time()
    members = []
    for s in range(5):
        set_seed(s)
        m = BehaviorModel(Str.shape[-1], b, dev, seed=s)
        f = model_dir / f"V5_member{s}.pt"
        if f.exists():
            m.load_state_dict(torch.load(f, map_location=dev, weights_only=False))
        else:
            m.fit(Str, tr, Ses, es, log=lambda *_: None)
            torch.save(m.state_dict(), f)
        members.append(m.proba(Sva))
    probs["V5"] = np.mean(members, 0).astype(np.float32)   # arithmetic mean of calibrated members
    variants["V5"] = {**spec, "ensemble": 5, "ensemble_of": base}
    rows.append({"variant": "V5", **variants["V5"], "minutes": round((time.time() - t0) / 60, 1)})
    print(f"  V5 (ensemble of {base}) fitted", flush=True)

    vt = tr_all["valid"] > 0
    pib_tr = np.load(path(cfg, "processed", ds, "pib_train.npy"))
    S_tr = mu_tr - 1.0 * sd_tr
    adv_q95 = float(np.quantile((S_tr.max(-1) - (pib_tr * S_tr).sum(-1))[vt], 0.95))
    for r in rows:
        P = probs[r["variant"]]
        r["val_nll"], r["val_acc"], r["val_ece"] = nll_acc_ece(P, va)
        r["p_repeat_model"], r["p_repeat_observed"] = repeat_calibration(P, va)
        r.update(guard_diagnostic(P, va, qv, nhat_va, qdead_va, adv_q95))
    D = pd.DataFrame(rows)
    best_nll = D["val_nll"].min()
    order = ["V0", "V1", "V2", "V3", "V4", "V5"]             # simplest first
    chosen = next(v for v in order if D.set_index("variant").loc[v, "val_nll"] <= best_nll + 0.005)
    D["chosen"] = D["variant"] == chosen
    D.to_csv(out_dir / "metrics.csv", index=False)
    cols = ["variant", "input", "floor", "val_nll", "val_acc", "val_ece", "p_repeat_model",
            "p_repeat_observed", "eta_L_nodefer_tau1", "eta_L_defer_tau1_q95", "chosen"]
    lines = ["# Clinician-model study (s17) — choice by validation NLL only", "",
             D[cols].round(4).to_markdown(index=False), "",
             f"Chosen (pre-specified rule: lowest validation NLL, ties within 0.005 → simpler): **{chosen}**.",
             "", "η_L: 95 % lower bound on the per-decision error of the clinician model, from the A2 guard "
             "(c = 50) inverted over η on validation for two reference policies of D — descriptive only; "
             "p_repeat: mean predicted vs observed probability of repeating the previous dose."]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "chosen.json").write_text(json.dumps({"variant": chosen, **variants[chosen]}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
