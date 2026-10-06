"""
Step 19 — Where does certified deferral act? (descriptive; MIMIC-IV test split)

For each (fold, seed) pair of the final protocol (s18), the policy deployed at the primary η — or, if
that pair certified nothing, the candidate selected on half A (labelled "selected, not certified") — is
applied to the MIMIC-IV test stays. For the decisions it changes (non-deferred, valid steps) we report
the patient state (MAP, lactate, SOFA, vasopressor running) against all decisions, and the expected
shift of the fluid and vasopressor dose bins relative to the clinicians' dose distribution
(E_π[bin] − E_π̂b[bin]). Nothing here is used for selection or certification.

    python pipeline/s19_where_d_acts.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.q_learning import anchored_policy, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path  # noqa: E402
from rlsepsis.io import load_split  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402

ETA = "0.02"


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    dev = device()
    root = {"data": path(cfg, "processed", ds, "crossfit_final"), "models": path(cfg, "models", ds, "crossfit_final"),
            "results": path(cfg, "results", ds, "crossfit_final")}
    out = path(cfg, "results", ds, "where_d_acts")
    te = load_split(cfg, "test")
    valid = te["valid"] > 0
    q = cfg["qnet"]
    rows, changed_all, shifts = [], [], []
    for jf in sorted(root["results"].glob("job*.json")):
        j = json.loads(jf.read_text())
        c = j["certificates"][ETA]
        if not c["params"]:
            continue
        k, seed = j["fold"], j["seed"]
        A = np.load(root["data"] / f"fold{k}.npz")
        Z, pib, nhat, qdead = A["Z_test"], A["pib_test"], A["nhat_test"], A["qdead_test"]
        model = QEnsemble(5, Z.shape[-1], head="factored", interaction=True, hidden=q["hidden"],
                          layers=q["layers"]).to(dev)
        model.load_state_dict(torch.load(root["models"] / f"fold{k}_ours_ABC_seed{seed}.pt", map_location=dev))
        model.eval()
        tau, n_min, mg, kappa, dd = c["params"]
        pi, defer = anchored_policy(*q_values(model, Z, dev), pib, nhat, kappa, tau, n_min, qdead, dd, margin=mg)
        ch = (~defer) & valid
        bins = np.arange(5)
        P = pi.reshape(*pi.shape[:2], 5, 5)                      # [..., v, f] because a = v * 5 + f
        B = pib.reshape(*pib.shape[:2], 5, 5)
        e_v_pi, e_f_pi = (P.sum(-1) * bins).sum(-1), (P.sum(-2) * bins).sum(-1)
        e_v_b, e_f_b = (B.sum(-1) * bins).sum(-1), (B.sum(-2) * bins).sum(-1)
        dfl, dva = (e_f_pi - e_f_b)[ch], (e_v_pi - e_v_b)[ch]
        shifts.append(pd.DataFrame({"pair": f"{k}{seed}", "d_fluid_bin": dfl, "d_vaso_bin": dva}))
        changed_all.append(ch)
        rows.append({"fold": k, "seed": seed, "certified": c["certified"], "selected": c["selected"],
                     "changed_decisions_pct": 100 * ch.sum() / valid.sum(),
                     "stays_with_a_change_pct": 100 * ch.any(1).mean(),
                     "mean_fluid_bin_shift": float(dfl.mean()) if ch.any() else np.nan,
                     "mean_vaso_bin_shift": float(dva.mean()) if ch.any() else np.nan,
                     "share_less_fluid": float((dfl < -0.05).mean()) if ch.any() else np.nan,
                     "share_more_vaso": float((dva > 0.05).mean()) if ch.any() else np.nan})
    if not rows:
        print("no selected candidates")
        return
    R = pd.DataFrame(rows)
    R.to_csv(out / "pairs.csv", index=False)
    S = pd.concat(shifts)
    S.to_csv(out / "dose_shifts.csv", index=False)
    any_ch = np.any(np.stack(changed_all), 0)                    # changed by at least one pair's policy
    state = {}
    for name, x in (("MAP (mmHg)", te["map"]), ("lactate (mmol/L)", te["lactate"]), ("SOFA", te["sofa"]),
                    ("vasopressor running (%)", 100 * (te["vaso_prev"] > 0))):
        state[name] = {"changed decisions": float(np.nanmedian(x[any_ch])) if "%" not in name
                       else float(np.nanmean(x[any_ch])),
                       "all decisions": float(np.nanmedian(x[valid])) if "%" not in name
                       else float(np.nanmean(x[valid]))}
    St = pd.DataFrame(state).T
    St.to_csv(out / "state_at_changed_decisions.csv")
    lines = ["# Where does certified deferral act? (MIMIC-IV test, descriptive)", "",
             "Per (fold, seed) pair: the policy deployed at η = 0.02 (or, if not certified, the candidate "
             "selected on half A).", "", R.round(3).to_markdown(index=False), "",
             "State at the decisions changed by at least one pair's policy (medians; % = mean):", "",
             St.round(2).to_markdown(), "",
             "Dose shifts: expected bin under the policy minus expected bin under the clinicians' model, "
             "at changed decisions (negative fluid shift = less fluid)."]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
