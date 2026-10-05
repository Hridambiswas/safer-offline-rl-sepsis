"""
Step 16 — How wrong is the clinician model? Inverting the A2 guard (diagnostic for Amendments 2–3).

Theorem 2 needs A2(η): π_b(a|s) ≤ (1 + η) π̂_b(a|s) for every state and dose. For any fixed candidate and
truncation c, A2(η) implies E[min(ŵ (1+η)^−K, c)] ≤ 1, so a 95 % lower bound above 1 rejects A2(η) for
that fold's clinician model (one model per fold, shared by all candidates and seeds). Inverting it over a
grid of η gives η_L = the first grid value the data do not reject: a 95 % lower confidence bound on the
clinician model's per-decision error, up to the grid resolution (0.0025).

The test is the one Amendment 2 pre-registered and reported — its selected candidate (chosen on half A)
and truncation c, evaluated on half B — inverted over a grid of η. A certificate is meaningful only if
its robustness value η* exceeds η_L; this step reports that comparison for every Amendment 2 and 3
certificate. Nothing is selected or re-certified here.

    python pipeline/s16_guard_diagnostic.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.q_learning import anchored_policy, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path  # noqa: E402
from rlsepsis.eval.certify import split_halves, trajectory_weights, weight_mean_check  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402

_spec = importlib.util.spec_from_file_location("s14", Path(__file__).with_name("s14_crossfit.py"))
s14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s14)

ETA_GRID = np.round(np.arange(0.0, 0.2001, 0.0025), 4)


def parse(name):
    kv = dict(x.split("=") for x in name.split("|"))
    return (float(kv["tau"]), float(kv["n_min"]), float(kv["margin"]), float(kv["kappa"]),
            float(kv["delta"]))


def eta_lower(w, K, c, delta=s14.DELTA):
    """Smallest η on the grid at which the guard no longer rejects A2(η) (inf if none)."""
    for eta in ETA_GRID:
        if weight_mean_check(w, c, delta, K, eta) <= 1.0:
            return float(eta)
    return float("inf")


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    dev = device()
    s14_root = {"data": path(cfg, "processed", ds, "crossfit"), "models": path(cfg, "models", ds, "crossfit")}
    res2, res3 = path(cfg, "results", ds, "crossfit"), path(cfg, "results", ds, "crossfit_guarded")
    out = path(cfg, "results", ds, "crossfit_diagnostic")
    dev_data, idx = s14.dev_and_folds(cfg, False)
    q = cfg["qnet"]
    rows = []
    for k in (1, 2):
        A = dict(np.load(s14_root["data"] / f"fold{k}.npz"))
        cert = {key: v[idx[k]] for key, v in dev_data.items()}
        Z, pib, nhat, qdead = A["Z_cert"], A["pib_cert"], A["nhat_cert"], A["qdead_cert"]
        vc = cert["valid"] > 0
        _, B = split_halves(len(cert["length"]), s14.HALF_SEED)
        for seed in s14.SEEDS:
            model = QEnsemble(5, Z.shape[-1], head="factored", interaction=True, hidden=q["hidden"],
                              layers=q["layers"]).to(dev)
            model.load_state_dict(torch.load(s14_root["models"] / f"fold{k}_ours_ABC_seed{seed}.pt",
                                             map_location=dev))
            model.eval()
            mu, sd = q_values(model, Z, dev)
            j2 = json.loads((res2 / f"job{k}{seed}.json").read_text())
            j3 = json.loads((res3 / f"job{k}{seed}.json").read_text())
            for amendment, j in (("2", j2), ("3", j3)):
                for eta, c in j["certificates"].items():
                    if not c["selected"]:
                        continue
                    tau, n_min, mg, kappa, dd = parse(c["selected"])
                    pi, defer = anchored_policy(mu, sd, pib, nhat, kappa, tau, n_min, qdead, dd, margin=mg)
                    w = trajectory_weights(pi, pib, cert)
                    K = ((~defer) & vc).sum(1)
                    row = {"fold": k, "seed": seed, "amendment": amendment, "eta": float(eta),
                           "selected": c["selected"], "c": c["c"], "certified": c["certified"],
                           "bound_pp": c["mortality_change_ub_pp"], "eta_star": c["robustness_eta"],
                           "changed_per_stay": c["changed_per_stay"],
                           "eta_L_own_c": eta_lower(w[B], K[B], c["c"]),
                           "eta_L_c50": eta_lower(w[B], K[B], 50.0)}
                    rows.append(row)
            print(f"  fold {k} seed {seed} done", flush=True)
    D = pd.DataFrame(rows)
    # the pre-registered test: Amendment 2's selected candidate and its own c, on half B
    pre = D[D["amendment"] == "2"].groupby(["fold", "seed"])["eta_L_own_c"].max().rename("eta_L_prereg")
    D = D.join(pre, on=["fold", "seed"])
    D["fold_eta_L"] = D["fold"].map(D.groupby("fold")["eta_L_prereg"].min())   # most conservative per fold
    D["certificate_survives"] = D["certified"] & (D["eta_star"] > D["fold_eta_L"])
    # post hoc addition (after the first run of this step): Theorem 2's proof uses A2(η) only on the
    # decisions a candidate changes, so the local check compares η* with the candidate's OWN guard,
    # inverted at its own c and at c = 50 (the larger of the two, i.e. conservative)
    D["eta_L_local"] = D[["eta_L_own_c", "eta_L_c50"]].max(axis=1)
    D["survives_local"] = D["certified"] & (D["eta_star"] > D["eta_L_local"])
    D.to_csv(out / "guard_inversion.csv", index=False)
    lines = ["# Inverting the A2 guard: how wrong is each fold's clinician model? (diagnostic)", "",
             "η_L: smallest η at which the pre-registered guard of Amendment 2 (its selected candidate and "
             "truncation, half B) no longer rejects A2(η) — a 95 % lower confidence bound on the clinician "
             "model's per-decision error. A certificate is meaningful only if its robustness value η* "
             "exceeds η_L of its fold.", "",
             "## η_L per fold and seed", "",
             D[D["amendment"] == "2"].groupby(["fold", "seed"])["eta_L_prereg"].first()
             .to_frame().to_markdown(), "",
             "## Every certificate vs η_L", "",
             D[D["certified"]][["fold", "seed", "amendment", "eta", "selected", "changed_per_stay", "c",
                                "bound_pp", "eta_star", "fold_eta_L", "certificate_survives", "eta_L_local",
                                "survives_local"]].round(4).to_markdown(index=False), "",
             f"Certificates issued: {int(D['certified'].sum())}; surviving the global η_L check: "
             f"{int(D['certificate_survives'].sum())}; surviving the local check (post hoc: η* above the "
             f"candidate's own inverted guard): {int(D['survives_local'].sum())}."]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
