"""
Additional publication figures for the full-length version of the manuscript (paper/manuscript_full), in the
style of make_figures.py (IEEE widths, Times, one y-axis per panel, fixed categorical order, ink-coloured text).
Every figure is drawn from aggregate result files; nothing is fitted here.

    python paper/figures_pub/make_figures_ext.py

  figE01_actions          clinicians' dose distribution on the 5 x 5 grid (MIMIC-IV training, eICU)
  figE02_measured         share of 4-h steps with each variable measured (MIMIC-IV, eICU)
  figE03_hospitals        eICU hospital quality filter
  figE04_encoder          GRU encoder pre-training curves
  figE05_clinician_model  clinician-model study (s17): NLL, repeat-dose calibration, inverted guard
  figE06_ess_tv           effective sample size against distance from the clinicians, every policy
  figE07_ablation         ablation ladder: estimate, effective sample size, out-of-distribution doses
  figE08_safety           safety metrics of every learned policy
  figE09_subgroups        subgroup estimates for D (tau selected on validation)
  figE10_eicu_hospitals   hospital-level estimates for D on eICU
  figE11_discordance      observed mortality against dose deviation from each policy
  figE12_concordance      OVISS-style concordance odds ratios with placebo
  figE13_audit            guideline-anchored counterfactual audits
  figE14_where_d_acts     where the final protocol's candidates change a decision
  figE15_sim_final_rule   simulator: power and true outcome of the final certification rule
  figE16_old_vs_new       D under the original and the corrected clinician model
  figE17_rankings         TOPSIS closeness and SMAA rank-1 acceptability (s23)
  figE18_final_bounds     certified upper bounds of the final protocol
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (sets the style)

plt = mf.plt
RES, EVAL, CAT, INK, INK2, NEUTRAL = mf.RES, mf.EVAL, mf.CAT, mf.INK, mf.INK2, mf.NEUTRAL
SINGLE, DOUBLE = mf.SINGLE, mf.DOUBLE

LAB = {"clinicians": "Clinicians", "random": "Random", "max_dose": "Always max dose",
       "most_frequent": "Most frequent dose", "bc": "Behaviour cloning", "ddqn": "Dueling DDQN",
       "ai_clinician": "AI Clinician", "cql_spec": "CQL α = 0.1", "factored_cql": "Factored CQL",
       "bcq": "Discrete BCQ", "iql": "Discrete IQL", "spibb": "SPIBB-DQN", "ours_gru": "GRU encoder (CQL)",
       "ours_ens": "+ ensemble", "ours_A": "+ A", "ours_AB_dens": "+ A + B (density)",
       "ours_AB_ens": "+ A + B (ensemble std)", "ours_AB_bound": "+ A + B (bound-matched)",
       "ours_ABC": "+ A + B + C", "ours_ABC_DE": "+ dead-end filter", "ours_full": "D (τ selected)",
       "ours_cert": "D certified (= clinicians)"}
LEARNED = ["bc", "ddqn", "ai_clinician", "cql_spec", "factored_cql", "bcq", "iql", "spibb",
           "ours_gru", "ours_ens", "ours_A", "ours_AB_dens", "ours_AB_ens", "ours_AB_bound", "ours_ABC",
           "ours_ABC_DE", "ours_full"]
ABLATION = ["ours_gru", "ours_ens", "ours_A", "ours_AB_dens", "ours_AB_ens", "ours_AB_bound", "ours_ABC",
            "ours_ABC_DE", "ours_full"]
SPL = (("test", "MIMIC-IV test"), ("eicu", "eICU (external)"))


def summary(split, folder=EVAL):
    return pd.read_csv(folder / f"summary_{split}.csv").set_index("method")


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=8)


# ------------------------------------------------------------------ data
def figE01_actions():
    from matplotlib.colors import LogNorm
    a = pd.read_csv(RES / "features" / "action_counts.csv", index_col=0)["%"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.55))
    fl = ["0", "≤ 40", "40–199", "199–500", "> 500"]
    vl = ["0", "≤ 0.05", "0.05–0.10", "0.10–0.20", "> 0.20"]
    for j, (pre, title) in enumerate((("train", "(a) MIMIC-IV training split"),
                                      ("eicu", "(b) eICU, quality-filtered hospitals"))):
        m = np.array([[a[f"{pre}_V{v}_F{f}"] for f in range(5)] for v in range(5)])
        ax = axes[j]
        im = ax.imshow(m, cmap="Blues", norm=LogNorm(vmin=0.3, vmax=30), origin="lower", aspect="auto")
        for v in range(5):
            for f in range(5):
                ax.text(f, v, f"{m[v, f]:.1f}", ha="center", va="center", fontsize=6.2,
                        color="white" if m[v, f] > 6 else INK)
        ax.set_xticks(range(5), fl, fontsize=6.4)
        ax.set_yticks(range(5), vl if j == 0 else [], fontsize=6.4)
        ax.set_xlabel("IV fluid (mL per 4 h)")
        if j == 0:
            ax.set_ylabel("vasopressor (µg/kg/min NE-eq.)")
        ax.grid(False)
        panel_title(ax, title)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_ticks([0.3, 1, 3, 10, 30], labels=["0.3", "1", "3", "10", "30"])
    cb.minorticks_off()
    cb.set_label("% of 4-h steps")
    mf.save(fig, "figE01_actions")


def figE02_measured():
    m = pd.read_csv(RES / "eda" / "missingness.csv", index_col=0).sort_values("MIMIC-IV")
    nice = {"hr": "heart rate", "rr": "respiratory rate", "map": "MAP", "spo2": "SpO2", "sbp": "SBP", "dbp": "DBP",
            "temp": "temperature", "gcs": "GCS", "fio2": "FiO2", "hco3": "HCO3", "ph": "pH", "wbc": "WBC",
            "pao2": "PaO2", "paco2": "PaCO2", "base_excess": "base excess", "bun": "BUN", "ptt": "PTT", "pt": "PT",
            "inr": "INR", "ionized_calcium": "ionised calcium", "ast": "AST", "alt": "ALT"}
    m.index = [nice.get(i, i) for i in m.index]
    fig, ax = plt.subplots(figsize=(SINGLE, 4.6))
    y = np.arange(len(m))
    ax.hlines(y, m["MIMIC-IV"] * 100, m["eICU-CRD"] * 100, color=mf.GRID, lw=1.2, zorder=1)
    ax.scatter(m["MIMIC-IV"] * 100, y, s=14, color=CAT[0], label="MIMIC-IV", zorder=3)
    ax.scatter(m["eICU-CRD"] * 100, y, s=14, color=CAT[1], label="eICU", zorder=3)
    ax.set_yticks(y, m.index, fontsize=6.2)
    ax.set_xlabel("4-h steps with the variable measured (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right", fontsize=6.5)
    mf.save(fig, "figE02_measured")


def figE03_hospitals():
    h = pd.read_csv(RES / "features" / "eicu_hospital_quality.csv")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
    for kept, col, lab in ((False, NEUTRAL, "excluded"), (True, CAT[0], "kept (57 hospitals)")):
        d = h[h["kept"] == kept]
        ax.scatter(100 * d["fluid_documented"], d["stays"], s=10, color=col, alpha=0.85, label=lab,
                   edgecolor="white", linewidth=0.3)
    ax.set_yscale("log")
    ax.axvline(50, color=INK2, lw=0.7, ls="--")
    ax.axhline(10, color=INK2, lw=0.7, ls=":")
    ax.text(51, h["stays"].max() * 0.9, "≥ 50 % with IV fluid charted", fontsize=6, color=INK2, va="top")
    ax.text(22, 10.8, "≥ 10 sepsis stays", fontsize=6, color=INK2)
    ax.set_xlabel("sepsis stays with IV fluid charted (%)")
    ax.set_ylabel("sepsis stays per hospital")
    ax.legend(loc="lower left", fontsize=6.5, bbox_to_anchor=(0.0, 0.08))
    mf.save(fig, "figE03_hospitals")


def figE04_encoder():
    h = pd.read_csv(RES / "encoder" / "history.csv")
    best = int(h.loc[h["val_loss"].idxmin(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.1))
    ax = axes[0]
    for k, (col, lab) in enumerate((("val_loss", "total"), ("val_recon", "reconstruction"),
                                    ("val_bce", "death (BCE)"))):
        ax.plot(h["epoch"], h[col], color=CAT[k], label=lab)
    ax.set_ylabel("validation loss")
    ax.legend(fontsize=6.5, loc="center right")
    panel_title(ax, "(a) losses")
    ax = axes[1]
    ax.plot(h["epoch"], h["val_sofa_corr"], color=CAT[0])
    ax.set_ylabel("corr(g(z), SOFA)")
    panel_title(ax, "(b) acuity alignment")
    for ax in axes:
        ax.axvline(best, color=INK2, lw=0.7, ls="--")
        ax.set_xlabel("epoch")
    axes[0].text(best + 0.3, 0.36, f"best epoch {best}", fontsize=6, color=INK2)
    mf.save(fig, "figE04_encoder")


def figE05_clinician_model():
    m = pd.read_csv(RES / "behavior_study" / "metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.0))
    x = np.arange(len(m))
    cols = [CAT[0] if c else NEUTRAL for c in m["chosen"]]
    axes[0].scatter(x, m["val_nll"], color=cols, s=22, zorder=3)
    axes[0].set_ylim(1.25, 1.6)
    axes[0].set_ylabel("validation NLL")
    panel_title(axes[0], "(a) fit (lower is better)")
    axes[1].bar(x, m["p_repeat_model"], color=cols, width=0.65)
    axes[1].axhline(m["p_repeat_observed"].iloc[0], color=INK, lw=0.8, ls="--")
    axes[1].text(-0.4, m["p_repeat_observed"].iloc[0] + 0.01, "observed", fontsize=6, color=INK2)
    axes[1].set_ylabel("P(repeat previous dose)")
    axes[1].set_ylim(0, 0.7)
    panel_title(axes[1], "(b) calibration of repeating")
    axes[2].bar(x, 100 * m["eta_L_nodefer_tau1"], color=cols, width=0.65)
    axes[2].set_ylabel(r"$\eta_L$ (% per decision)")
    panel_title(axes[2], "(c) inverted guard")
    for ax in axes:
        ax.set_xticks(x, m["variant"])
        ax.grid(axis="x", visible=False)
    axes[0].annotate("chosen", (x[m["chosen"]][0], m.loc[m["chosen"], "val_nll"].iloc[0]),
                     xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6, color=INK2)
    axes[0].set_xlim(-0.5, 5.7)
    mf.save(fig, "figE05_clinician_model")


# ------------------------------------------------------------------ policies
def figE06_ess_tv():
    groups = [("Prior work", CAT[0]), ("Ours (ablation)", CAT[1]), ("Frontier", CAT[2]), ("Imitation", CAT[3]),
              ("Naive", NEUTRAL)]
    glab = {"Prior work": "prior-work baselines", "Ours (ablation)": "ablation ladder",
            "Frontier": "D at fixed τ", "Imitation": "behaviour cloning", "Naive": "naive rules"}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), sharey=True)
    for j, (split, title) in enumerate(SPL):
        s = summary(split)
        ax = axes[j]
        for g, col in groups:
            d = s[s["group"] == g]
            ax.scatter(100 * d["TV_clinician"], d["ESS"], s=13, color=col, label=glab[g], zorder=3,
                       edgecolor="white", linewidth=0.3)
        r = s.loc["ours_full"]
        ax.scatter(100 * r["TV_clinician"], r["ESS"], s=30, marker="D", color=CAT[2], edgecolor=INK,
                   linewidth=0.6, zorder=4, label="D (τ selected)")
        c = s.loc["clinicians"]
        ax.scatter(0, c["ESS"], s=34, marker="*", color=INK, zorder=4, label="clinicians")
        ax.axhline(30, color=INK2, lw=0.7, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("clinicians' dose probability moved (%)")
        panel_title(ax, f"({'ab'[j]}) {title}")
    axes[0].set_ylabel("effective sample size (patients)")
    axes[0].text(98, 34, "ESS = 30", fontsize=6, color=INK2, ha="right")
    axes[1].legend(fontsize=6, loc="upper right", ncol=1)
    mf.save(fig, "figE06_ess_tv")


def _forest(ax, rows, est, lo, hi, ess=None, color=CAT[0], offset=0.0, label=None):
    y = np.arange(len(rows))[::-1] + offset
    est, lo, hi = np.asarray(est), np.asarray(lo), np.asarray(hi)
    ax.hlines(y, lo, hi, color=color, lw=1.0, zorder=2)
    ok = np.ones(len(rows), bool) if ess is None else np.asarray(ess) >= 30
    ax.scatter(est[ok], y[ok], s=13, color=color, zorder=3, label=label)
    ax.scatter(est[~ok], y[~ok], s=13, facecolor="white", edgecolor=color, zorder=3)
    return y


def figE07_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.7), sharey=True,
                             gridspec_kw={"width_ratios": [1.6, 1, 1]})
    for k, (split, title) in enumerate(SPL):
        s = summary(split).loc[ABLATION]
        off = 0.14 if k == 0 else -0.14
        _forest(axes[0], ABLATION, 100 * s["rMort_WDR"], 100 * s["rMort_WDR_lo"], 100 * s["rMort_WDR_hi"],
                ess=s["ESS"], color=CAT[k], offset=off, label=title)
        y = np.arange(len(ABLATION))[::-1] + off
        axes[1].scatter(s["ESS"], y, s=13, color=CAT[k], zorder=3)
        axes[2].scatter(100 * s["OOD_rate"], y, s=13, color=CAT[k], zorder=3)
    axes[0].axvline(0, color=INK2, lw=0.7)
    axes[0].set_xlabel("Δ mortality vs clinicians (pp)")
    axes[0].set_yticks(np.arange(len(ABLATION))[::-1], [LAB[m] for m in ABLATION], fontsize=6.6)
    h, l = axes[0].get_legend_handles_labels()
    axes[1].legend(h, l, fontsize=6.2, loc="center")
    panel_title(axes[0], "(a) WDR, 95 % CI")
    axes[1].set_xscale("log")
    axes[1].axvline(30, color=INK2, lw=0.7, ls="--")
    axes[1].set_xlabel("effective sample size")
    panel_title(axes[1], "(b) evidence")
    axes[2].set_xlabel("out-of-distribution doses (%)")
    panel_title(axes[2], "(c) unseen doses")
    mf.save(fig, "figE07_ablation")


def figE08_safety():
    meths = ["clinicians"] + [m for m in LEARNED if m not in ("ours_AB_dens", "ours_AB_ens", "ours_AB_bound")]
    s = summary("test").loc[meths]
    metrics = [("OOD_rate", "out-of-distribution doses (%)", 100), ("Extreme_dose_rate", "highest vasopressor bin (%)", 100),
               ("Deadend_rate", "doses flagged as dead-end (%)", 100), ("Agreement", "agreement with charted dose (%)", 100)]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 3.0), sharey=True)
    y = np.arange(len(meths))[::-1]
    for j, (col, lab, sc) in enumerate(metrics):
        ax = axes[j]
        cols = [INK if m == "clinicians" else CAT[0] for m in meths]
        ax.barh(y, sc * s[col], color=cols, height=0.62)
        ax.axvline(sc * s.loc["clinicians", col], color=INK2, lw=0.7, ls="--")
        ax.set_xlabel(lab, fontsize=6.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LAB[m] for m in meths], fontsize=6.6)
    mf.save(fig, "figE08_safety")


def figE09_subgroups():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.0), sharey=True)
    order = None
    for j, (split, title) in enumerate(SPL):
        g = pd.read_csv(RES / "evaluation_v5_reanchored" / f"subgroups_{split}.csv")
        g = g[(g["method"] == "ours_full") & ~g["subgroup"].str.startswith("Hospital")].set_index("subgroup")
        if order is None:
            order = list(g.index)
        g = g.reindex(order)
        _forest(axes[j], order, 100 * g["rMort_WDR"], 100 * g["rMort_WDR_lo"], 100 * g["rMort_WDR_hi"],
                color=CAT[0])
        axes[j].axvline(0, color=INK2, lw=0.7)
        axes[j].set_xlabel("Δ mortality vs clinicians (pp)")
        panel_title(axes[j], f"({'ab'[j]}) {title}")
    n = {sp: pd.read_csv(RES / "evaluation_v5_reanchored" / f"subgroups_{sp}.csv").query("method == 'ours_full'")
         .set_index("subgroup").reindex(order)["n"] for sp, _ in SPL}
    labels = [f"{o} ({int(a):,} / {int(b):,})" for o, a, b in zip(order, n["test"], n["eicu"])]
    axes[0].set_yticks(np.arange(len(order))[::-1], labels, fontsize=6.2)
    mf.save(fig, "figE09_subgroups")


def figE10_eicu_hospitals():
    g = pd.read_csv(RES / "evaluation_v5_reanchored" / "subgroups_eicu.csv")
    g = g[(g["method"] == "ours_full") & g["subgroup"].str.startswith("Hospital")].copy()
    g = g.sort_values("rMort_WDR")
    fig, ax = plt.subplots(figsize=(SINGLE, 4.9))
    rows = [f"{s.replace('Hospital ', 'H')} (n = {int(n)})" for s, n in zip(g["subgroup"], g["n"])]
    _forest(ax, rows, 100 * g["rMort_WDR"], 100 * g["rMort_WDR_lo"], 100 * g["rMort_WDR_hi"], color=CAT[0])
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(np.arange(len(rows))[::-1], rows, fontsize=5.6)
    ax.set_xlabel("Δ mortality vs clinicians (pp)")
    mf.save(fig, "figE10_eicu_hospitals")


def figE11_discordance():
    d = pd.read_csv(RES / "evaluation_v5" / "discordance_curves.csv")
    meths = ["bc", "ddqn", "ai_clinician", "cql_spec", "bcq", "iql", "spibb"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4), sharey=True)
    for j, (split, title) in enumerate(SPL):
        ax = axes[j]
        for k, m in enumerate(meths):
            g = d[(d["method"] == m) & (d["split"] == split)]
            curves = [c.sort_values("deviation") for _, c in g.groupby("seed")]
            hi = min(c["deviation"].max() for c in curves)
            grid = np.linspace(0, hi, 60)
            mean = np.mean([np.interp(grid, c["deviation"], c["mortality"]) for c in curves], axis=0)
            ax.plot(grid, 100 * mean, color=CAT[k], label=LAB[m], lw=1.2)
        ax.set_xlabel("mean dose deviation from the policy (bins)")
        panel_title(ax, f"({'ab'[j]}) {title}")
    axes[0].set_ylabel("observed mortality (%)")
    axes[1].legend(fontsize=6, ncol=2, loc="upper left")
    mf.save(fig, "figE11_discordance")


def figE12_concordance():
    c = pd.read_csv(RES / "concordance" / "concordance.csv")
    p = pd.read_csv(RES / "concordance" / "placebo.csv")
    meths = ["bc", "ddqn", "ai_clinician", "cql_spec", "factored_cql", "bcq", "iql", "spibb", "ours_ABC_DE", "ours_full"]
    names = {**LAB, "ours_full": "D (original anchoring)"}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7), sharey=True)
    y = np.arange(len(meths))[::-1]
    for j, (split, title) in enumerate(SPL):
        ax = axes[j]
        cc = c[(c["split"] == split) & (c["concordance"] == "exact")].groupby("method")[["OR", "OR_lo", "OR_hi"]].median().reindex(meths)
        pp = p[p["split"] == split].groupby("method")["OR"].median().reindex(meths)
        ax.hlines(y, cc["OR_lo"], cc["OR_hi"], color=CAT[0], lw=1.0)
        ax.scatter(cc["OR"], y, s=13, color=CAT[0], zorder=3, label="concordant care (median of seeds)")
        ax.scatter(pp, y, s=16, marker="D", facecolor="white", edgecolor=CAT[1], zorder=3,
                   label="placebo (shuffled recommendations)")
        ax.axvline(1, color=INK2, lw=0.7)
        ax.set_xscale("log")
        ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2], ["0.7", "0.8", "0.9", "1.0", "1.1", "1.2"])
        ax.minorticks_off()
        ax.set_xlabel("adjusted odds ratio of death")
        panel_title(ax, f"({'ab'[j]}) {title}")
    axes[0].set_yticks(y, [names[m] for m in meths], fontsize=6.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.4, loc="upper center", ncol=2, bbox_to_anchor=(0.55, -0.02))
    mf.save(fig, "figE12_concordance")


def figE13_audit():
    a = pd.read_csv(RES / "audit" / "audit.csv")
    meths = ["clinicians", "bc", "ddqn", "ai_clinician", "cql_spec", "factored_cql", "bcq", "iql", "spibb",
             "ours_ABC_DE", "ours_full"]
    meths = [m for m in meths if m in set(a["method"])]
    names = {**LAB, "clinicians": "Clinician model", "ours_full": "D (original anchoring)"}
    perts = list(dict.fromkeys(a["perturbation"]))
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), sharey=True)
    for j, (col, title) in enumerate((("pass_rate", "(a) pass rate (no guideline-contradicting change)"),
                                      ("response_rate", "(b) response rate (guideline-appropriate change)"))):
        m = a.pivot(index="method", columns="perturbation", values=col).reindex(index=meths, columns=perts)
        ax = axes[j]
        ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for k in range(m.shape[1]):
                v = m.values[i, k]
                ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.6 else INK)
        short = {"P1": "P1\nshock", "P2": "P2\nlactate", "P3": "P3\noverload", "P4": "P4\nrecovery"}
        ax.set_xticks(range(len(perts)), [short.get(q.split(" ", 1)[0], q) for q in perts], fontsize=6.4)
        ax.grid(False)
        panel_title(ax, title)
    axes[0].set_yticks(range(len(meths)), [names[m] for m in meths], fontsize=6.6)
    mf.save(fig, "figE13_audit")


def figE14_where_d_acts():
    d = pd.read_csv(RES / "where_d_acts" / "dose_shifts.csv")
    pr = pd.read_csv(RES / "where_d_acts" / "pairs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.scatter(d["d_fluid_bin"], d["d_vaso_bin"], s=4, color=CAT[0], alpha=0.35, edgecolor="none")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel("fluid shift (expected bin)")
    ax.set_ylabel("vasopressor shift (expected bin)")
    panel_title(ax, f"(a) {len(d):,} changed decisions")
    ax = axes[1]
    x = np.arange(len(pr))
    ax.bar(x - 0.18, pr["changed_decisions_pct"], width=0.36, color=CAT[0], label="decisions changed")
    ax.bar(x + 0.18, pr["stays_with_a_change_pct"], width=0.36, color=CAT[1], label="stays with a change")
    ax.set_xticks(x, [f"{f}-{s}" for f, s in zip(pr["fold"], pr["seed"])], fontsize=6.4)
    ax.set_xlabel("(fold, seed) pair")
    ax.set_ylabel("% of MIMIC-IV test")
    ax.legend(fontsize=6.4)
    ax.grid(axis="x", visible=False)
    panel_title(ax, "(b) how much the selected candidates change")
    mf.save(fig, "figE14_where_d_acts")


def figE15_sim_final_rule():
    r = pd.read_csv(RES / "simulator_final" / "rules.csv")
    r = r[r["rule"] == "final"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.3))
    etas = sorted(r["eta"].unique())
    for k, e in enumerate(etas):
        g = r[r["eta"] == e].groupby("n_cert")["certified"].mean()
        axes[0].plot(g.index, g.values, marker="osD"[k], ms=5 - k, color=CAT[k], label=f"η = {e:g}",
                     markeredgecolor="white", markeredgewidth=0.5)
    axes[0].set_xscale("log")
    axes[0].set_xticks(sorted(r["n_cert"].unique()), [f"{n:,}" for n in sorted(r["n_cert"].unique())])
    axes[0].minorticks_off()
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_xlabel("certification stays")
    axes[0].set_ylabel("share of datasets certified")
    axes[0].legend(fontsize=6.5, loc="upper left")
    panel_title(axes[0], "(a) power")
    ax = axes[1]
    rng = np.random.default_rng(0)
    for k, e in enumerate(etas):
        g = r[r["eta"] == e]
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(g)), g["true_dMort_deployed_pp"], s=9, color=CAT[k], alpha=0.8,
                   edgecolor="none")
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks(range(len(etas)), [f"η = {e:g}" for e in etas])
    ax.set_ylabel("true Δ mortality of deployed policy (pp)")
    ax.grid(axis="x", visible=False)
    panel_title(ax, f"(b) never worse ({len(r)} runs)")
    mf.save(fig, "figE15_sim_final_rule")


def figE16_old_vs_new():
    keys = ["frontier_tau30", "frontier_tau10", "frontier_tau5", "frontier_tau3", "frontier_tau2", "frontier_tau1", "ours_full"]
    labs = ["τ = 30", "τ = 10", "τ = 5", "τ = 3", "τ = 2", "τ = 1", "τ selected"]
    settings = [("evaluation", "anchored: original, evaluated: original"),
                ("evaluation_v5", "anchored: original, evaluated: corrected"),
                ("evaluation_v5_reanchored", "anchored: corrected, evaluated: corrected")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), sharey=True)
    x = np.arange(len(keys))
    for j, (split, title) in enumerate(SPL):
        ax = axes[j]
        for k, (folder, lab) in enumerate(settings):
            s = summary(split, RES / folder)
            ax.scatter(x + (k - 1) * 0.22, s.loc[keys, "ESS"], s=18, marker="osD"[k], color=CAT[k], label=lab,
                       zorder=3)
        ax.set_yscale("log")
        ax.axhline(30, color=INK2, lw=0.7, ls="--")
        ax.set_xticks(x, labs, fontsize=6.4)
        ax.grid(axis="x", visible=False)
        panel_title(ax, f"({'ab'[j]}) {title}")
    axes[0].set_ylabel("effective sample size")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.2, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    mf.save(fig, "figE16_old_vs_new")


def figE17_rankings():
    t = {sp: pd.read_csv(EVAL / f"topsis_{sp}.csv").set_index("method") for sp, _ in SPL}
    m = {sp: pd.read_csv(EVAL / f"smaa_{sp}.csv").set_index("method") for sp, _ in SPL}
    order = t["test"].sort_values("TOPSIS_score").index.tolist()
    order = [o for o in order if o != "ours_cert"]
    names = {**LAB, "clinicians": "Clinicians (= certified D)"}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.3), sharey=True)
    y = np.arange(len(order))
    for k, (sp, title) in enumerate(SPL):
        off = 0.18 if k == 0 else -0.18
        axes[0].barh(y + off, t[sp].loc[order, "TOPSIS_score"], height=0.34, color=CAT[k], label=title)
        axes[1].barh(y + off, m[sp].loc[order, "rank1_acceptability"], height=0.34, color=CAT[k])
    axes[0].set_yticks(y, [names[o] for o in order], fontsize=6.4)
    axes[0].set_xlabel("TOPSIS closeness (higher is better)")
    axes[1].set_xlabel("SMAA rank-1 acceptability")
    axes[0].legend(fontsize=6.4, loc="lower right")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    panel_title(axes[0], "(a) configured weights")
    panel_title(axes[1], "(b) 10,000 random weightings")
    mf.save(fig, "figE17_rankings")


def figE18_final_bounds():
    c = pd.read_csv(RES / "crossfit_final" / "certificates.csv")
    etas = sorted(c["eta"].unique())
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    rng = np.random.default_rng(1)
    top = 1.05
    for k, e in enumerate(etas):
        g = c[c["eta"] == e]
        for fold, mk in ((1, "o"), (2, "s")):
            h = g[g["fold"] == fold]
            xs = k + rng.uniform(-0.15, 0.15, len(h))
            v = h["mortality_change_ub_pp"].values
            inr = v <= 1.0
            col = CAT[0] if fold == 1 else CAT[1]
            ax.scatter(xs[inr], v[inr], s=12, marker=mk, color=col, label=f"fold {fold}" if k == 0 else None, zorder=3)
            ax.scatter(xs[~inr], np.full((~inr).sum(), top), s=14, marker="^", color=col, zorder=3)
        out = g["mortality_change_ub_pp"][g["mortality_change_ub_pp"] > 1.0]
        if len(out):
            ax.annotate(f"{len(out)} pairs: +{out.min():.1f} to +{out.max():.1f} pp\n(no coverage threshold)",
                        (k, top), xytext=(12, -30), textcoords="offset points", fontsize=5.8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.axhline(1.0, color=INK2, lw=0.7, ls="--")
    ax.text(len(etas) - 0.6, 0.95, "non-inferiority margin (+1 pp)", fontsize=6, color=INK2, ha="right", va="top")
    ax.text(len(etas) - 0.6, -0.03, "improvement would be certified below 0", fontsize=6, color=INK2, ha="right", va="top")
    ax.set_xticks(range(len(etas)), [f"η = {e:g}" for e in etas])
    ax.set_xlim(-0.5, len(etas) - 0.5)
    ax.set_ylim(-0.25, 1.12)
    ax.set_ylabel("certified upper bound, Δ mortality (pp)")
    ax.legend(fontsize=6.4, loc="center left")
    ax.grid(axis="x", visible=False)
    mf.save(fig, "figE18_final_bounds")


ALL = [figE01_actions, figE02_measured, figE03_hospitals, figE04_encoder, figE05_clinician_model, figE06_ess_tv,
       figE07_ablation, figE08_safety, figE09_subgroups, figE10_eicu_hospitals, figE11_discordance, figE12_concordance,
       figE13_audit, figE14_where_d_acts, figE15_sim_final_rule, figE16_old_vs_new, figE17_rankings, figE18_final_bounds]

if __name__ == "__main__":
    for f in ALL:
        f()
