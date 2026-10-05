"""
Step 12 — High-confidence certification of Contribution D (goal G1, Theorem 1;
docs/theory/G1_certified_deferral_theorem.md) and the certified frontier (goal G4).

For each training seed, from the trained Q-ensemble "+ A + B + C" (ours_ABC):
  candidates   behaviour-anchored deferral policies over τ × n_min × margin × κ × δ_D
               (τ: evaluation.tau_frontier; n_min: 50/75/90 % quantiles of training n̂;
                margin: 75/90/95/99 % quantiles of the pessimistic advantage on TRAINING states;
                κ: evaluation.kappa_grid; δ_D: evaluation.delta_grid) — Amendment 1: thresholds high
               enough that D really defers, so few decisions per trajectory are changed
  selection    on half A of the validation split: maximise the (1 − δ) lower bound over
               candidates × truncation level c (nothing selected here uses half B)
  certificate  ONE (1 − δ) lower bound on V(π) − V(π_b) on half B (betting bound, δ = 0.05),
               robust to a per-decision clinician-model error of η0 = 0.05 (Theorem 2: weights
               deflated by (1 + η0)^(−K), K = changed decisions); deploy if the bound is ≥ 0 and the
               A2 guard (E[min(w, c)] ≤ 1) is not falsified, otherwise the clinicians' policy
  frontier     for each τ, the half-B bound of the candidate selected on A within that τ
               (descriptive; only the overall selection is a certificate)

Pre-registered in docs/paper/analysis_plan_G4.md before the first run; Amendment 1 (robust
certificate, stricter deferral) registered before the second run, after the first run's bounds were
shown to be invalid (decision 0012).

Outputs
  results/<dataset>/policies/ours_cert/seed<k>.{npz,json}   deployed policy + certificate record
  results/<dataset>/certification/certificates.csv, frontier.csv, candidates_seed<k>.csv
  figures/<dataset>/results/certification_frontier.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.q_learning import anchored_policy, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path  # noqa: E402
from rlsepsis.eval.certify import select_and_certify_weights, trajectory_weights  # noqa: E402
from rlsepsis.eval.ope import returns  # noqa: E402
from rlsepsis.io import load_split, states  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s07_train_policies import ENS, EVAL_SPLITS  # noqa: E402

DELTA = 0.05                 # pre-registered confidence level
SPLIT_SEED = 2026            # pre-registered split of the validation set into A / B
METHOD = "betting"           # pre-registered lower-bound method
ETA0 = 0.05                  # Amendment 1: assumed per-decision error of the clinician model


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    dev = device()
    ev = cfg["evaluation"]
    splits = ["train", "val"] + [s for s in EVAL_SPLITS if s != "val"]
    data = {s: load_split(cfg, s) for s in splits}
    Z = states(cfg, data, "Z")
    proc = path(cfg, "processed", ds)
    pib = {s: np.load(proc / f"pib_{s}.npy") for s in splits}
    nhat = {s: np.load(proc / f"nhat_{s}.npy") for s in splits}
    qdead = {s: np.load(proc / f"qdead_{s}.npy") for s in splits if s != "train"}
    out_dir = path(cfg, "results", ds, "policies", "ours_cert")
    cert_dir = path(cfg, "results", ds, "certification")
    fig_dir = path(cfg, "figures", ds, "results")
    G_val = returns(data["val"], ev["gamma_eval"])

    train_n = nhat["train"][data["train"]["valid"] > 0]
    n_grid = [float(np.quantile(train_n, q)) for q in (0.50, 0.75, 0.90)]
    margin_q = (0.75, 0.90, 0.95, 0.99)
    q = cfg["qnet"]
    vt = data["train"]["valid"] > 0

    records, frontier = [], []
    for seed in cfg["seeds"]:
        model = QEnsemble(ENS["ensemble"], Z["train"].shape[-1], head=ENS["head"], interaction=True,
                          hidden=q["hidden"], layers=q["layers"]).to(dev)
        model.load_state_dict(torch.load(path(cfg, "models", ds, "policies", "ours_ABC",
                                              f"seed{seed}.pt"), map_location=dev))
        model.eval()
        qv = {s: q_values(model, Z[s], dev) for s in ["val"] + EVAL_SPLITS}
        mu_tr, sd_tr = q_values(model, Z["train"], dev)

        def policy(split, tau, n_min, margin, kappa, delta_d):
            return anchored_policy(*qv[split], pib[split], nhat[split], kappa, tau, n_min,
                                   qdead[split], delta_d, margin=margin)

        # advantage margins from TRAINING states only (per κ)
        margins = {}
        for kappa in ev["kappa_grid"]:
            S_tr = mu_tr - kappa * sd_tr
            adv = (S_tr.max(-1) - (pib["train"] * S_tr).sum(-1))[vt]
            margins[kappa] = [float(np.quantile(adv, qq)) for qq in margin_q]
        grid = [(t, n, mg, k, dl) for t in ev["tau_frontier"] for n in n_grid
                for k in ev["kappa_grid"] for mg in margins[k] for dl in ev["delta_grid"]]

        names, weights, changed = [], {}, {}
        vv = data["val"]["valid"] > 0
        for (tau, n_min, margin, kappa, delta_d) in grid:
            name = (f"tau={tau:g}|n_min={n_min:g}|margin={margin:.4f}|kappa={kappa:g}"
                    f"|delta={delta_d:g}")
            pi_val, defer = policy("val", tau, n_min, margin, kappa, delta_d)
            weights[name] = trajectory_weights(pi_val, pib["val"], data["val"])
            changed[name] = ((~defer) & vv).sum(1)
            names.append(name)
        cert = select_and_certify_weights(weights, G_val, delta=DELTA, split_seed=SPLIT_SEED,
                                          method=METHOD, changed=changed, eta=ETA0)
        tab = pd.DataFrame.from_dict(cert["table"], orient="index")
        params = pd.DataFrame([dict(kv.split("=") for kv in n.split("|")) for n in tab.index],
                              index=tab.index).astype(float)
        tab = params.join(tab)
        tab.to_csv(cert_dir / f"candidates_seed{seed}.csv", index_label="candidate")

        sel = cert["selected"]
        p = params.loc[sel]
        log = {"method": "ours_cert", "label": "Ours (certified D)", "seed": seed,
               "selected": sel, "tau": p["tau"], "n_min": p["n_min"], "margin": p["margin"],
               "kappa": p["kappa"], "delta": p["delta"], "c": cert["c"],
               "certified": cert["certified"], "lb_value": cert["lb_value"],
               "mortality_change_ub_pp": cert["mortality_change_ub_pp"],
               "eta0": ETA0, "lb_value_eta0": cert["lb_value_eta0"],
               "weight_mean_lb": cert["weight_mean_lb"], "a2_falsified": cert["a2_falsified"],
               "robustness_eta": cert["robustness_eta"],
               "mean_changed_steps_val": cert["table"][sel]["mean_changed_steps"],
               "conf_delta": DELTA, "bound": METHOD, "n_A": cert["n_A"], "n_B": cert["n_B"],
               "n_candidates": len(names)}
        acts, probs = {}, {}
        for s in EVAL_SPLITS:
            if cert["certified"]:
                probs[s], defer = policy(s, p["tau"], p["n_min"], p["margin"], p["kappa"],
                                         p["delta"])
                v = data[s]["valid"] > 0
                log[f"defer_rate_{s}"] = float(defer[v].mean())
            else:                                         # fall back: the clinicians' policy
                probs[s] = pib[s].astype(np.float32)
                log[f"defer_rate_{s}"] = 1.0
            acts[s] = probs[s].argmax(-1)
        np.savez_compressed(out_dir / f"seed{seed}.npz",
                            **{f"act_{s}": acts[s].astype(np.int64) for s in EVAL_SPLITS},
                            **{f"pi_{s}": probs[s].astype(np.float16) for s in EVAL_SPLITS})
        (out_dir / f"seed{seed}.json").write_text(json.dumps(log, indent=2, default=float))
        records.append(log)

        # certified frontier: per τ, the candidate selected on A within that τ, its half-B bound
        for tau, g in tab.groupby("tau"):
            r = g.loc[g["lb_A"].idxmax()]
            frontier.append({"seed": seed, "tau": tau, "lb_A": r["lb_A"], "lb_B": r["lb_B"],
                             "mortality_change_ub_pp": -100 * r["lb_B"] / 30.0, "c": r["c_A"],
                             "ess_val": r["ess_full"], "share_trajectories_changed": r["share_w_ne_1"],
                             "mean_changed_steps": r["mean_changed_steps"]})
        verdict = "CERTIFIED" if cert["certified"] else "not certified: defer to clinicians"
        print(f"  seed {seed}: selected {sel} (c = {cert['c']:g}, "
              f"{log['mean_changed_steps_val']:.2f} changed decisions / stay); robust half-B bound "
              f"{cert['lb_value']:+.3f} value (mortality change <= "
              f"{cert['mortality_change_ub_pp']:+.2f} pp; eta=0 bound {cert['lb_value_eta0']:+.3f}); "
              f"A2 guard {cert['weight_mean_lb']:.3f}; robustness eta* {cert['robustness_eta']:.3f} "
              f"-> {verdict}", flush=True)

    certs = pd.DataFrame(records)
    certs.to_csv(cert_dir / "certificates.csv", index=False)
    fr = pd.DataFrame(frontier)
    fr.to_csv(cert_dir / "frontier.csv", index=False)
    agg = fr.groupby("tau").agg(mortality_ub_mean=("mortality_change_ub_pp", "mean"),
                                mortality_ub_min=("mortality_change_ub_pp", "min"),
                                mortality_ub_max=("mortality_change_ub_pp", "max"),
                                share_changed=("share_trajectories_changed", "mean"),
                                ess=("ess_val", "mean"))
    print("\nCertified frontier (half B of validation; upper bound on the mortality change, pp):")
    print(agg.round(3).to_string())
    print(f"\nCertified seeds: {int(certs['certified'].sum())} of {len(certs)}")

    plt.figure(figsize=(7, 4.2))
    for seed, g in fr.groupby("seed"):
        plt.plot(g["tau"], g["mortality_change_ub_pp"], "o-", alpha=0.35, color="#e0a458")
    plt.plot(agg.index, agg["mortality_ub_mean"], "o-", color="#c0392b", lw=2, label="mean of 5 seeds")
    plt.axhline(0, ls="--", c="k", lw=1)
    plt.xscale("log")
    plt.xlabel("anchoring temperature τ (log scale; smaller = further from the clinicians)")
    plt.ylabel("certified upper bound on Δ mortality, pp\n(< 0 = guaranteed reduction, 95 %)")
    plt.title("Certified frontier of Contribution D (validation half B, betting bound)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "certification_frontier.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
