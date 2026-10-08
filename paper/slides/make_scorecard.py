"""
One-slide scorecard: certified deferral (D, temperature selected on validation) against the methods of earlier
sepsis-RL papers, all re-implemented and evaluated on identical data (corrected clinician model, 5 seeds).
Writes vs_previous_methods.{png,pdf} and vs_previous_methods.csv next to this script.

    python paper/slides/make_scorecard.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figures_pub"))
import make_figures as mf  # noqa: E402  (house style)

plt = mf.plt
EVAL = mf.EVAL
PREV = {"ddqn": "Dueling DDQN (Raghu 2017)", "ai_clinician": "AI Clinician (Komorowski 2018)",
        "cql_spec": "CQL (Kaushik 2022)", "factored_cql": "Factored CQL (Tang 2022)", "bcq": "Discrete BCQ",
        "iql": "Discrete IQL", "spibb": "SPIBB-DQN"}
OURS = "ours_full"
SPLITS = {"test": "MIMIC-IV test", "eicu": "eICU, 57 hospitals", "eicu_all": "eICU, 197 hospitals"}


def table():
    rows = []
    for sp, name in SPLITS.items():
        s = pd.read_csv(EVAL / f"summary_{sp}.csv").set_index("method")
        t = pd.read_csv(EVAL / f"topsis_{sp}.csv").set_index("method")
        for k in [m for m in list(PREV) + [OURS] if m in s.index]:
            r = s.loc[k]
            rows.append({"split": name, "method": PREV.get(k, "Ours: certified deferral (D)"),
                         "TOPSIS": t.loc[k, "TOPSIS_score"], "TOPSIS_rank": int(t.loc[k, "Rank"]),
                         "ESS": r["ESS"], "CI_width_pp": 100 * (r["rMort_WDR_hi"] - r["rMort_WDR_lo"]),
                         "OOD_pct": 100 * r["OOD_rate"], "CVaR": r["CVaR"], "agreement_pct": 100 * r["Agreement"],
                         "deadend_pct": 100 * r["Deadend_rate"], "dMort_WDR_pp": 100 * r["rMort_WDR"]})
    d = pd.DataFrame(rows)
    d.round(3).to_csv(HERE / "vs_previous_methods.csv", index=False)
    return d


def figure(d):
    t = d[d["split"] == "MIMIC-IV test"].set_index("method")
    order = list(PREV.values()) + ["Ours: certified deferral (D)"]
    t = t.loc[order]
    panels = [("TOPSIS", "TOPSIS score\n(higher is better)", False),
              ("ESS", "effective patients\n(log; higher is better)", True),
              ("CI_width_pp", "95 % CI width, pp\n(lower is better)", False),
              ("OOD_pct", "unseen doses, %\n(lower is better)", False),
              ("CVaR", "worst-10 % patient value\n(higher = shorter bar = better)", False)]
    fig, axes = plt.subplots(1, len(panels), figsize=(10.0, 3.3), sharey=True)
    y = np.arange(len(order))[::-1]
    for j, (col, lab, log) in enumerate(panels):
        ax = axes[j]
        v = t[col].values
        colors = [mf.CAT[1] if m.startswith("Ours") else mf.NEUTRAL for m in order]
        if col == "CVaR":
            ax.barh(y, v, color=colors, height=0.62)
        else:
            ax.barh(y, v, color=colors, height=0.62, log=log)
        best_prev = (v[:-1].max() if col in ("TOPSIS", "ESS", "CVaR") else v[:-1].min())
        ours = v[-1]
        fmt = {"TOPSIS": "{:.3f}", "ESS": "{:,.0f}", "CI_width_pp": "{:.2f}", "OOD_pct": "{:.1f}", "CVaR": "{:.2f}"}[col]
        ax.set_title(f"{lab}\nours {fmt.format(ours)}  |  best previous {fmt.format(best_prev)}", fontsize=7.2)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, order, fontsize=7)
    fig.suptitle("Certified deferral vs the methods of earlier sepsis-RL papers — same data (MIMIC-IV, 30,368 stays; "
                 "test n = 6,073), 5 seeds", fontsize=8.5, y=1.04)
    fig.text(0.01, -0.06, "Not better on: doses flagged as dead ends (ours 2.37 %, Dueling DDQN 1.65 %); on eICU (57 hospitals) "
             "TOPSIS ranks BCQ and IQL slightly higher (0.650 vs ours 0.634). Mortality differences are not significant "
             "for any method.", fontsize=6.4, color=mf.INK2)
    fig.savefig(HERE / "vs_previous_methods.pdf")
    fig.savefig(HERE / "vs_previous_methods.png", dpi=220)
    plt.close(fig)
    print("  vs_previous_methods.png / .pdf / .csv")


if __name__ == "__main__":
    figure(table())
