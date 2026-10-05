"""
Step 03 — Exploratory data analysis of the MIMIC-IV and eICU sepsis cohorts.

Outputs
  results/<dataset>/eda/table1.csv                 cohort characteristics by outcome
  results/<dataset>/eda/missingness.csv            % of steps with each variable measured
  figures/<dataset>/eda/*.png                       distributions, missingness, doses,
                                                    mortality vs severity, correlations
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.config import load_config, path  # noqa: E402
from rlsepsis.data.common import FEATURES, LABS, MEASURED, VITALS  # noqa: E402

SOURCES = {"mimic": "MIMIC-IV", "eicu": "eICU-CRD"}
COLORS = {"MIMIC-IV": "#2a6f97", "eICU-CRD": "#c9733d"}


def table1(w, name):
    """Characteristics at the first step of each stay, by 90-day / hospital outcome."""
    first = w.sort_values("t").groupby("stay_id").first()
    agg = w.groupby("stay_id").agg(steps=("t", "size"), vaso_any=("vaso", lambda x: (x > 0).any()),
                                   vent_any=("mechvent", "max"), fluid_total=("fluid_ml", "sum"))
    d = first.join(agg)

    def summ(x, kind):
        if kind == "pct":
            return f"{100 * x.mean():.1f}%"
        q = x.quantile([0.25, 0.5, 0.75])
        return f"{q[0.5]:.1f} [{q[0.25]:.1f}–{q[0.75]:.1f}]"

    rows = [
        ("Stays (n)", lambda x: f"{len(x):,}"),
        ("Age, years", lambda x: summ(x["age"], "med")),
        ("Male", lambda x: summ(x["gender"], "pct")),
        ("Weight, kg", lambda x: summ(x["weight"], "med")),
        ("Charlson index", lambda x: summ(x["charlson"], "med")),
        ("SOFA at first step", lambda x: summ(x["sofa"], "med")),
        ("Lactate, mmol/L", lambda x: summ(x["lactate"], "med")),
        ("MAP, mmHg", lambda x: summ(x["map"], "med")),
        ("Mechanical ventilation (any)", lambda x: summ(x["vent_any"], "pct")),
        ("Vasopressor (any)", lambda x: summ(x["vaso_any"], "pct")),
        ("IV fluid in window, L", lambda x: summ(x["fluid_total"] / 1000, "med")),
        ("4-h steps", lambda x: summ(x["steps"], "med")),
        ("Mortality", lambda x: summ(x["died"], "pct")),
    ]
    out = {}
    for label, f in rows:
        out[(name, "All")] = out.get((name, "All"), []) + [f(d)]
        out[(name, "Survived")] = out.get((name, "Survived"), []) + [f(d[d["died"] == 0])]
        out[(name, "Died")] = out.get((name, "Died"), []) + [f(d[d["died"] == 1])]
    return pd.DataFrame(out, index=[r[0] for r in rows])


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    interim = path(cfg, "interim", ds)
    res = path(cfg, "results", ds, "eda")
    fig = path(cfg, "figures", ds, "eda")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

    data = {SOURCES[k]: pd.read_pickle(interim / f"{k}_windows.pkl") for k in SOURCES}

    # --------------------------------------------------------
    # Table 1
    # --------------------------------------------------------
    t1 = pd.concat([table1(w, n) for n, w in data.items()], axis=1)
    t1.to_csv(res / "table1.csv")
    print(t1.to_string())

    # --------------------------------------------------------
    # Missingness (share of steps where each variable was measured)
    # --------------------------------------------------------
    miss = pd.DataFrame({n: [w[f"m_{v}"].mean() for v in MEASURED] for n, w in data.items()},
                        index=MEASURED).sort_values("MIMIC-IV")
    miss.to_csv(res / "missingness.csv")
    ax = (100 * miss).plot.barh(figsize=(7, 9), color=[COLORS[c] for c in miss.columns], width=0.8)
    ax.set_xlabel("% of 4-h steps with a measurement")
    ax.set_title("Measurement frequency per variable")
    plt.tight_layout()
    plt.savefig(fig / "missingness.png", dpi=200)
    plt.close()

    # --------------------------------------------------------
    # Key variable distributions by outcome
    # --------------------------------------------------------
    key = ["sofa", "lactate", "map", "hr", "creatinine", "gcs", "age", "fluid_balance_cum"]
    fig_, axes = plt.subplots(len(data), len(key), figsize=(3 * len(key), 3 * len(data)))
    for i, (n, w) in enumerate(data.items()):
        for j, v in enumerate(key):
            ax = axes[i, j]
            x = w[[v, "died"]].dropna()
            lo, hi = x[v].quantile([0.01, 0.99])
            x = x[(x[v] >= lo) & (x[v] <= hi)]
            for died, color, lab in [(0, "#3b8a5a", "survived"), (1, "#b23a48", "died")]:
                ax.hist(x.loc[x["died"] == died, v], bins=30, density=True, alpha=0.55,
                        color=color, label=lab)
            ax.set_title(f"{n}: {v}", fontsize=9)
            ax.set_yticks([])
    axes[0, 0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig / "distributions_by_outcome.png", dpi=200)
    plt.close()

    # --------------------------------------------------------
    # Mortality vs severity at the first step
    # --------------------------------------------------------
    fig_, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for n, w in data.items():
        first = w.sort_values("t").groupby("stay_id").first()
        for ax, v, bins in [(axes[0], "sofa", np.arange(0, 21, 2)),
                            (axes[1], "lactate", [0, 1, 2, 3, 4, 6, 8, 12, 30]),
                            (axes[2], "map", [0, 55, 60, 65, 70, 75, 85, 100, 250])]:
            b = pd.cut(first[v], bins, include_lowest=True)
            m = first.groupby(b, observed=True)["died"].agg(["mean", "size"])
            m = m[m["size"] >= 10]
            ax.plot(range(len(m)), 100 * m["mean"], "o-", color=COLORS[n], label=n)
            ax.set_xticks(range(len(m)))
            ax.set_xticklabels([str(i) for i in m.index], rotation=45, ha="right", fontsize=7)
            ax.set_title(f"Mortality vs {v} (first step)")
            ax.set_ylabel("Mortality, %")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(fig / "mortality_vs_severity.png", dpi=200)
    plt.close()

    # --------------------------------------------------------
    # Dose distributions (non-zero) and treatment frequency
    # --------------------------------------------------------
    fig_, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for n, w in data.items():
        fl = w.loc[w["fluid_ml"] > 0, "fluid_ml"]
        va = w.loc[w["vaso"] > 0, "vaso"]
        axes[0].hist(np.log10(fl), bins=50, alpha=0.6, color=COLORS[n], density=True, label=n)
        axes[1].hist(np.log10(va), bins=50, alpha=0.6, color=COLORS[n], density=True, label=n)
    axes[0].set_xlabel("log10 IV fluid per 4 h (mL), non-zero steps")
    axes[1].set_xlabel("log10 max norepinephrine-eq. (mcg/kg/min), non-zero")
    share = pd.DataFrame({n: {"any fluid": (w["fluid_ml"] > 0).mean(),
                              "any vasopressor": (w["vaso"] > 0).mean(),
                              "both": ((w["fluid_ml"] > 0) & (w["vaso"] > 0)).mean()}
                          for n, w in data.items()})
    (100 * share).plot.bar(ax=axes[2], color=[COLORS[c] for c in share.columns], rot=0)
    axes[2].set_ylabel("% of 4-h steps")
    for ax in axes[:2]:
        ax.legend()
    plt.tight_layout()
    plt.savefig(fig / "dose_distributions.png", dpi=200)
    plt.close()

    # --------------------------------------------------------
    # Trajectory length and step-of-onset coverage
    # --------------------------------------------------------
    fig_, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, w in data.items():
        T = w.groupby("stay_id").size()
        axes[0].hist(T, bins=np.arange(0.5, 19.5), alpha=0.6, color=COLORS[n], density=True, label=n)
        axes[1].plot(w.groupby("step").size() / w["stay_id"].nunique(), "o-", color=COLORS[n], label=n)
    axes[0].set_xlabel("4-h steps per stay")
    axes[1].set_xlabel("Step (0 = t0 − 24 h, 6 = t0)")
    axes[1].set_ylabel("Share of stays with data")
    axes[1].axvline(6, ls="--", c="grey")
    for ax in axes:
        ax.legend()
    plt.tight_layout()
    plt.savefig(fig / "trajectory_lengths.png", dpi=200)
    plt.close()

    # --------------------------------------------------------
    # Correlation of state features (MIMIC-IV)
    # --------------------------------------------------------
    corr = data["MIMIC-IV"][FEATURES].corr(method="spearman")
    plt.figure(figsize=(13, 11))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.6})
    plt.xticks(fontsize=7)
    plt.yticks(fontsize=7)
    plt.title("Spearman correlation of the 47 state features (MIMIC-IV)")
    plt.tight_layout()
    plt.savefig(fig / "feature_correlation.png", dpi=200)
    plt.close()

    print(f"\n✓ EDA tables -> {res}\n✓ EDA figures -> {fig}")


if __name__ == "__main__":
    main()
