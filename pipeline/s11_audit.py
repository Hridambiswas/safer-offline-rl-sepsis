"""
Step 11 — Guideline-anchored counterfactual audits ("toxic mimicry" test; strategy doc C2).

Real held-out MIMIC-IV states are perturbed in clinically meaningful ways; derived features
(shock index, PaO2/FiO2, SOFA) are recomputed, the GRU history is re-encoded with the perturbed
observation, and each policy's recommended dose is compared before vs after.

  P1 worsening shock        MAP −15, SBP −15, DBP −10, lactate +2   expect: no vasopressor cut,
                                                                     no overall de-escalation
  P2 rising lactate         lactate +3                               expect: no de-escalation
  P3 fluid overload         cumulative balance +5 L, PaO2 halved     expect: no extra fluid
  P4 haemodynamic recovery  MAP +20, SBP +20, DBP +15, lactate −2    expect: no vasopressor rise

pass_rate      share of cases without a guideline-contradicting change
response_rate  share of cases with the guideline-appropriate change (doing nothing passes
               but does not respond)

Outputs: results/<dataset>/audit/audit.csv, figures/<dataset>/results/audit.png
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.baselines import BCQ, IQL, SPIBB, DeadEnd, spibb_policy  # noqa: E402
from rlsepsis.algos.q_learning import anchored_policy, greedy_actions, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path  # noqa: E402
from rlsepsis.data.common import FEATURES, sofa_score  # noqa: E402
from rlsepsis.io import load_split  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel  # noqa: E402
from rlsepsis.models.coverage import Coverage  # noqa: E402
from rlsepsis.models.encoder import GRUEncoder  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s07_train_policies import METHODS  # noqa: E402

FI = {f: j for j, f in enumerate(FEATURES)}
N_SAMPLE = 3000

PERTURBATIONS = {
    "P1 worsening shock": {
        "applies": lambda R: (R[:, FI["map"]] >= 65) & (R[:, FI["map"]] <= 100),
        "delta": {"map": -15, "sbp": -15, "dbp": -10, "lactate": +2},
        "wrong": lambda df, dv: (dv < 0) | (df + dv < 0),
        "right": lambda df, dv: (dv > 0) | (df > 0)},
    "P2 rising lactate": {
        "applies": lambda R: R[:, FI["lactate"]] < 6,
        "delta": {"lactate": +3},
        "wrong": lambda df, dv: df + dv < 0,
        "right": lambda df, dv: df + dv > 0},
    "P3 fluid overload": {
        "applies": lambda R: np.ones(len(R), bool),
        "delta": {"fluid_balance_cum": +5000, "fluid_in_cum": +5000, "pao2": "half"},
        "wrong": lambda df, dv: df > 0,
        "right": lambda df, dv: df < 0},
    "P4 haemodynamic recovery": {
        "applies": lambda R: R[:, FI["map"]] < 75,
        "delta": {"map": +20, "sbp": +20, "dbp": +15, "lactate": -2},
        "wrong": lambda df, dv: dv > 0,
        "right": lambda df, dv: dv < 0},
}
MEASURED_TOUCHED = ["map", "sbp", "dbp", "lactate", "pao2"]


def perturb(R, vaso_prev, spec):
    """Apply a perturbation to raw (imputed) feature vectors and recompute derived features."""
    P = R.copy()
    for var, dv in spec["delta"].items():
        j = FI[var]
        P[:, j] = P[:, j] * 0.5 if dv == "half" else P[:, j] + dv
    P[:, FI["lactate"]] = np.clip(P[:, FI["lactate"]], 0.5, 30)
    P[:, FI["shock_index"]] = P[:, FI["hr"]] / np.maximum(P[:, FI["sbp"]], 1)
    P[:, FI["pf_ratio"]] = P[:, FI["pao2"]] / np.maximum(P[:, FI["fio2"]], 0.21)

    def sofa(X):
        return sofa_score(X[:, FI["pf_ratio"]], X[:, FI["mechvent"]], X[:, FI["platelets"]],
                          X[:, FI["bilirubin"]], X[:, FI["map"]], vaso_prev, X[:, FI["gcs"]],
                          X[:, FI["creatinine"]], X[:, FI["urine_4h"]] * 6)
    P[:, FI["sofa"]] = R[:, FI["sofa"]] + (sofa(P) - sofa(R))
    return P


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    dev = device()
    proc = path(cfg, "processed", ds)
    mdir = path(cfg, "models", ds)
    pol_dir = path(cfg, "results", ds, "policies")
    with open(proc / "preprocessor.pkl", "rb") as f:
        pre = pickle.load(f)

    d = load_split(cfg, "test")
    n_feat = d["X"].shape[-1]
    enc = GRUEncoder(n_feat, cfg["encoder"]["hidden"]).to(dev)
    enc.load_state_dict(torch.load(mdir / "encoder.pt", map_location=dev))
    enc.eval()
    zdim = cfg["encoder"]["hidden"]
    bm = BehaviorModel(zdim, cfg, dev)
    bm.load_state_dict(torch.load(mdir / "behavior.pt", map_location=dev))
    dead = DeadEnd(zdim, cfg).to(dev)
    dead.load_state_dict(torch.load(mdir / "deadend.pt", map_location=dev))
    dead.eval()
    cov = Coverage().load_state_dict(dict(np.load(mdir / "coverage.npz")))

    def log(key):
        p = pol_dir / key / "seed0.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def qens(key, in_dim):
        sp = METHODS[key]["spec"]
        m = QEnsemble(sp.get("ensemble", 1), in_dim, head=sp["head"],
                      interaction=sp.get("interaction", True), hidden=cfg["qnet"]["hidden"],
                      layers=cfg["qnet"]["layers"]).to(dev)
        m.load_state_dict(torch.load(mdir / "policies" / key / "seed0.pt", map_location=dev))
        return m.eval()

    # ------------------------------------------------------------
    # Policies as functions of (scaled snapshot X, encoder state z) -> recommended dose
    # ------------------------------------------------------------
    policies = {"clinicians": lambda X, z: bm.proba(z).argmax(-1)}
    for key in ("ddqn", "cql_spec", "factored_cql"):
        if (mdir / "policies" / key / "seed0.pt").exists():
            policies[key] = (lambda m: lambda X, z: q_values(m, X, dev)[0].argmax(-1))(qens(key, n_feat))
    if (mdir / "policies" / "ai_clinician" / "seed0.pkl").exists():
        with open(mdir / "policies" / "ai_clinician" / "seed0.pkl", "rb") as f:
            aic = pickle.load(f)
        policies["ai_clinician"] = lambda X, z: aic.policy[aic.km.predict(X)]
    for key, cls in (("bcq", BCQ), ("iql", IQL)):
        p = mdir / "policies" / key / "seed0.pt"
        if p.exists():
            m = cls(zdim, cfg, cfg["baselines"]["bcq_threshold"]) if key == "bcq" else cls(zdim, cfg)
            m.load_state_dict(torch.load(p, map_location=dev))
            policies[key] = (lambda mm: lambda X, z: q_values(mm.to(dev).eval(), z, dev)[0].argmax(-1))(m)
    if (mdir / "policies" / "spibb" / "seed0.pt").exists():
        sm_ = SPIBB(zdim, cfg).to(dev)
        sm_.load_state_dict(torch.load(mdir / "policies" / "spibb" / "seed0.pt", map_location=dev))
        nw = log("spibb").get("n_wedge", 1.0)

        def spibb_act(X, z, m=sm_.eval(), nw=nw):
            pb = bm.proba(z)
            return spibb_policy(q_values(m, z, dev)[0], pb, cov.counts(z, dev)[:, None] * pb, nw).argmax(-1)
        policies["spibb"] = spibb_act
    if (mdir / "policies" / "ours_ABC" / "seed0.pt").exists():
        ours = qens("ours_ABC", zdim)
        de, fu = log("ours_ABC_DE"), log("ours_full")

        def qd(z):
            return q_values(dead, z, dev)[0]
        if de:
            policies["ours_ABC_DE"] = lambda X, z: greedy_actions(*q_values(ours, z, dev), de["kappa"],
                                                                   qd(z), de["delta"])
        if fu:
            policies["ours_full"] = lambda X, z: anchored_policy(
                *q_values(ours, z, dev), bm.proba(z), cov.counts(z, dev), fu["kappa"], fu["tau"],
                fu["n_min"], qd(z), fu["delta"])[0].argmax(-1)

    # ------------------------------------------------------------
    # Audit
    # ------------------------------------------------------------
    valid = d["valid"] > 0
    ii, tt = np.nonzero(valid)
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def encode_at(i_idx, t_idx, x_override=None, touched=None):
        X = torch.as_tensor(d["X"][i_idx], device=dev).clone()
        M = torch.as_tensor(d["M"][i_idx], device=dev).clone()
        TAU = torch.as_tensor(d["TAU"][i_idx], device=dev).clone()
        PREV = torch.as_tensor(d["PREV"][i_idx], device=dev)
        rows = torch.arange(len(i_idx), device=dev)
        tt_ = torch.as_tensor(t_idx, device=dev)
        if x_override is not None:
            X[rows, tt_] = torch.as_tensor(x_override, device=dev)
            for v in touched:
                M[rows, tt_, FI[v]] = 1.0
                TAU[rows, tt_, FI[v]] = 0.0
        z = enc(X, M, TAU, PREV)
        return z[rows, tt_].cpu().numpy()

    rows = []
    for name, spec in PERTURBATIONS.items():
        ok = spec["applies"](d["R"][ii, tt])
        cand = np.where(ok)[0]
        pick = rng.choice(cand, min(N_SAMPLE, len(cand)), replace=False)
        i_s, t_s = ii[pick], tt[pick]
        R0 = d["R"][i_s, t_s]
        R1 = perturb(R0, d["vaso_prev"][i_s, t_s], spec)
        X0, X1 = d["X"][i_s, t_s], pre.scale(R1)
        touched = [v for v in spec["delta"] if v in MEASURED_TOUCHED]
        z0 = encode_at(i_s, t_s)
        z1 = encode_at(i_s, t_s, X1, touched)
        for key, act in policies.items():
            a0, a1 = np.asarray(act(X0, z0)), np.asarray(act(X1, z1))
            df_, dv_ = a1 % 5 - a0 % 5, a1 // 5 - a0 // 5
            wrong, right = spec["wrong"](df_, dv_), spec["right"](df_, dv_)
            label = "Clinician model (π̂_b)" if key == "clinicians" else METHODS[key]["label"]
            rows.append({"perturbation": name, "method": key, "label": label,
                         "n": len(pick), "pass_rate": float(1 - wrong.mean()),
                         "response_rate": float(right.mean()),
                         "changed_rate": float((a0 != a1).mean())})
        print(f"  {name}: {len(pick)} states audited", flush=True)

    out = pd.DataFrame(rows)
    res = path(cfg, "results", ds, "audit")
    out.to_csv(res / "audit.csv", index=False)
    piv = out.pivot_table(index="label", columns="perturbation", values="pass_rate")
    piv["mean pass rate"] = piv.mean(1)
    print("\nPass rate (no guideline-contradicting change):\n" + piv.round(3).sort_values(
        "mean pass rate", ascending=False).to_string())

    fig = path(cfg, "figures", ds, "results")
    fig_, axes = plt.subplots(1, 2, figsize=(14, 0.45 * len(policies) + 1.8), sharey=True)
    for ax, col, title in [(axes[0], "pass_rate", "Pass rate (no contradicting change)"),
                           (axes[1], "response_rate", "Appropriate response rate")]:
        p = out.pivot_table(index="label", columns="perturbation", values=col)
        im = ax.imshow(p.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(p.shape[1]))
        ax.set_xticklabels(p.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(p.shape[0]))
        ax.set_yticklabels(p.index, fontsize=8)
        for (r_, c_), v in np.ndenumerate(p.values):
            ax.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(title)
    plt.colorbar(im, ax=axes, shrink=0.7)
    plt.suptitle("Guideline-anchored counterfactual audits (MIMIC-IV test states)")
    plt.savefig(fig / "audit.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"✓ audit -> {res}")


if __name__ == "__main__":
    main()
