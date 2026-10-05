"""
Step 10 — Clinical concordance analysis in the style of OVISS (JAMA 2025) (strategy doc C1).

For every 4-hour step of the held-out cohorts, care is "concordant" when the clinician's dose
matches the policy's recommended dose (exact 5x5 bin; "near" = within one bin in total).
  1. Propensity of concordance from time-varying severity (SOFA, lactate, MAP, HR, ventilation,
     fluid balance, previous vasopressor) and baseline factors (age, sex, Charlson, step)
     -> stabilised inverse-probability weights, truncated at the 1st / 99th percentile.
  2. Weighted pooled logistic regression of death on concordance plus the same covariates
     (doubly robust), cluster-robust standard errors by patient; eICU adds hospital fixed effects.
  3. E-value (VanderWeele & Ding 2017) for the odds ratio (common outcome: RR ≈ √OR).
  4. Falsification: recommendations shuffled across patients at the same time step must show
     no association (placebo OR ≈ 1).

Outputs
  results/<dataset>/concordance/concordance.csv, placebo.csv
  figures/<dataset>/results/concordance_forest.png
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.config import load_config, path  # noqa: E402
from rlsepsis.data.common import FEATURES  # noqa: E402
from rlsepsis.io import load_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s07_train_policies import METHODS  # noqa: E402

warnings.filterwarnings("ignore")

SPLITS = {"test": "MIMIC-IV test", "eicu": "eICU-CRD external"}
ANALYSED = ["ours_full", "ours_ABC_DE", "spibb", "cql_spec", "factored_cql", "ddqn",
            "ai_clinician", "bcq", "iql", "bc"]
COVARIATES = ["sofa", "lactate", "map", "hr", "mechvent", "fluid_balance_cum", "age",
              "gender", "charlson"]
N_PLACEBO = 20


def e_value(odds_ratio):
    """E-value for an odds ratio of a common outcome (RR ≈ sqrt(OR))."""
    if not np.isfinite(odds_ratio) or odds_ratio <= 0:
        return np.nan
    rr = np.sqrt(odds_ratio)
    rr = 1 / rr if rr < 1 else rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def epoch_table(d, meta, split):
    """One row per valid step with time-varying and baseline covariates."""
    valid = d["valid"] > 0
    i, t = np.nonzero(valid)
    fi = {f: j for j, f in enumerate(FEATURES)}
    tab = pd.DataFrame({c: d["R"][i, t, fi[c]] for c in COVARIATES})
    tab["vaso_prev"] = np.log1p(d["vaso_prev"][i, t])
    tab["fluid_balance_cum"] = tab["fluid_balance_cum"] / 1000.0
    tab["step"] = t
    tab["patient"] = i
    tab["died"] = d["died"][i]
    tab["a_clin"] = d["a"][i, t]
    if split.startswith("eicu"):
        stays_per_hospital = meta["hospital_id"].value_counts()
        h = meta["hospital_id"].values[i]
        big = pd.Series(h).map(stays_per_hospital).values >= 30
        tab["hospital"] = np.where(big, h, -1)
    return tab, (i, t)


def concordance_or(tab, conc, fixed_effects):
    """IPTW-weighted, covariate-adjusted pooled logistic regression -> OR, CI, p."""
    cov = COVARIATES + ["vaso_prev", "step"]
    Xc = StandardScaler().fit_transform(tab[cov].values)
    ps = LogisticRegression(max_iter=1000).fit(Xc, conc).predict_proba(Xc)[:, 1]
    ps = np.clip(ps, 1e-3, 1 - 1e-3)
    p_c = conc.mean()
    w = np.where(conc == 1, p_c / ps, (1 - p_c) / (1 - ps))
    lo, hi = np.percentile(w, [1, 99])
    w = np.clip(w, lo, hi)

    X = pd.DataFrame(Xc, columns=cov)
    X.insert(0, "concordant", conc.astype(float))
    if fixed_effects and "hospital" in tab:
        X = pd.concat([X, pd.get_dummies(tab["hospital"], prefix="h", drop_first=True,
                                         dtype=float).reset_index(drop=True)], axis=1)
    X = sm.add_constant(X)
    fit = sm.GLM(tab["died"].values, X, family=sm.families.Binomial(), var_weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": tab["patient"].values})
    b, se = fit.params["concordant"], fit.bse["concordant"]
    return {"OR": float(np.exp(b)), "OR_lo": float(np.exp(b - 1.96 * se)),
            "OR_hi": float(np.exp(b + 1.96 * se)), "p": float(fit.pvalues["concordant"])}


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    proc = path(cfg, "processed", ds)
    pol_dir = path(cfg, "results", ds, "policies")
    out_dir = path(cfg, "results", ds, "concordance")
    rows, placebo_rows = [], []

    for split, title in SPLITS.items():
        d = load_split(cfg, split)
        meta = pd.read_csv(proc / f"meta_{split}.csv")
        tab, (ii, tt) = epoch_table(d, meta, split)
        rng = np.random.default_rng(0)
        for key in ANALYSED:
            files = sorted((pol_dir / key).glob("seed*.npz"))
            for f in files:
                seed = int(f.stem.replace("seed", ""))
                rec = np.load(f)[f"act_{split}"][ii, tt]
                for kind in ("exact", "near"):
                    if kind == "exact":
                        conc = (rec == tab["a_clin"].values).astype(int)
                    else:
                        dist = (np.abs(rec % 5 - tab["a_clin"].values % 5)
                                + np.abs(rec // 5 - tab["a_clin"].values // 5))
                        conc = (dist <= 1).astype(int)
                    if conc.mean() in (0.0, 1.0):
                        continue
                    try:
                        res = concordance_or(tab, conc, fixed_effects=split.startswith("eicu"))
                    except Exception as exc:                          # noqa: BLE001
                        print(f"  {key} seed {seed} {split} {kind}: {exc}")
                        continue
                    res.update({"method": key, "label": METHODS[key]["label"], "seed": seed,
                                "split": split, "concordance": kind,
                                "concordant_share": float(conc.mean()),
                                "E_value": e_value(res["OR"]),
                                "E_value_CI": e_value(res["OR_hi"] if res["OR"] < 1
                                                      else res["OR_lo"])
                                if (res["OR_hi"] < 1 or res["OR_lo"] > 1) else 1.0})
                    rows.append(res)
                    print(f"  {METHODS[key]['label']:<40} seed {seed} {split:<5} {kind:<5} "
                          f"OR {res['OR']:.2f} [{res['OR_lo']:.2f}, {res['OR_hi']:.2f}]  "
                          f"concordant {conc.mean():.1%}", flush=True)

                    # falsification: shuffle recommendations across patients within each step
                    if seed == 0 and kind == "exact":
                        for rep in range(N_PLACEBO):
                            shuffled = rec.copy()
                            for step in np.unique(tt):
                                idx = np.where(tt == step)[0]
                                shuffled[idx] = rec[rng.permutation(idx)]
                            pc = (shuffled == tab["a_clin"].values).astype(int)
                            if pc.mean() in (0.0, 1.0):
                                continue
                            pr = concordance_or(tab, pc, fixed_effects=False)
                            placebo_rows.append({"method": key, "split": split, "rep": rep, **pr})

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "concordance.csv", index=False)
    pla = pd.DataFrame(placebo_rows)
    if len(pla):
        pla.to_csv(out_dir / "placebo.csv", index=False)
        summ = pla.groupby(["split", "method"]).apply(
            lambda g: pd.Series({"placebo_OR_median": g["OR"].median(),
                                 "share_CI_excluding_1": ((g["OR_hi"] < 1) | (g["OR_lo"] > 1)).mean()}))
        print("\nFalsification (shuffled recommendations; expected OR ≈ 1):\n" + summ.round(3).to_string())

    # forest plot: exact concordance, median over seeds
    if len(res):
        fig = path(cfg, "figures", ds, "results")
        r = res[res["concordance"] == "exact"].groupby(["split", "label"])[["OR", "OR_lo", "OR_hi"]].median()
        fig_, axes = plt.subplots(1, len(SPLITS), figsize=(13, 0.45 * len(ANALYSED) + 1.5), sharey=True)
        for ax, (split, title) in zip(np.atleast_1d(axes), SPLITS.items()):
            if split not in r.index.get_level_values(0):
                continue
            s = r.loc[split]
            y = np.arange(len(s))
            ax.errorbar(s["OR"], y, xerr=[s["OR"] - s["OR_lo"], s["OR_hi"] - s["OR"]],
                        fmt="o", color="#2a6f97", ecolor="#999", capsize=3)
            ax.axvline(1, ls="--", c="k", lw=1)
            ax.set_yticks(y)
            ax.set_yticklabels(s.index)
            ax.set_xscale("log")
            ax.set_xlabel("Adjusted OR of death when care matched the policy")
            ax.set_title(title)
        plt.suptitle("Concordance with policy recommendations and mortality (IPTW, doubly robust)")
        plt.tight_layout()
        plt.savefig(fig / "concordance_forest.png", dpi=200)
        plt.close()
    print(f"✓ concordance -> {out_dir}")


if __name__ == "__main__":
    main()
