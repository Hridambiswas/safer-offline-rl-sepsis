"""
Publication figures for the manuscript (two-column journal format): vector PDF + 300-dpi PNG.

Style: IEEE column widths (3.5 in single, 7.16 in double), Times 8 pt, one y-axis per panel,
recessive grid, the validated categorical order of the house palette (blue, orange, aqua, yellow,
magenta, green, violet, red) assigned in fixed order, text in ink colours, hollow markers + † for
estimates resting on fewer than 30 effective patients.

    python paper/figures_pub/make_figures.py      # every figure whose inputs exist

  fig1_system.pdf               system overview
  fig2_certified_deferral.pdf   how certified deferral works (Theorems 1-2)
  fig3_simulator.pdf            simulator: truth vs estimate, certificate power / validity
  fig4_frontier.pdf             real data: benefit vs deviation from the clinicians, with ESS
  fig5_forest.pdf               real data: Δ mortality of all methods, MIMIC-IV test and eICU
  fig6_certificates.pdf         real data: certified bounds (validation and cross-fitted)

fig4 and fig5 use the evaluation with the corrected clinician model (s21–s22, D re-anchored to it).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "full"
EVAL = RES / "evaluation_v5_combined"   # corrected clinician model; written by pipeline/s22_frontier_v5.py
OUT = Path(__file__).resolve().parent
SINGLE, DOUBLE = 3.5, 7.16
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
NEUTRAL = "#8a8984"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 4,
    "legend.frameon": False, "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  {name}")


def mort(s, col):
    return 100 * s[col]


# ------------------------------------------------------------------ fig 1: system overview
def box(ax, x, y, w, h, text, fc="#f4f3f0", ec=INK2, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.7, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 lw=0.7, color=INK2, clip_on=False, shrinkA=0, shrinkB=1))


BLUE_BG, ORANGE_BG, AQUA_BG = "#e8f1fc", "#fdeee6", "#e5f6ee"


def fig1():
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.00, 0.60, 0.115, 0.36, "MIMIC-IV v3.1\n30,368 stays\n(development)", fc=BLUE_BG)
    box(ax, 0.00, 0.00, 0.115, 0.30, "eICU-CRD v2.0\n17,489 stays\n(external)", fc=BLUE_BG)
    box(ax, 0.15, 0.55, 0.14, 0.41, "4-h decision MDP\n47 features\n25 doses (5 × 5)\n"
        "A: shaped reward")
    box(ax, 0.325, 0.79, 0.18, 0.17, "GRU history encoder\n$z_t$ (frozen)")
    box(ax, 0.325, 0.50, 0.18, 0.23, "CQL Q-ensemble ($M$ = 5)\nB: coverage-adaptive $\\alpha(s)$\n"
        "C: dose-distance prior", fs=6.2)
    box(ax, 0.325, 0.21, 0.18, 0.23, "clinician model $\\hat{\\pi}_b$\ncoverage $\\hat{n}(s)$\n"
        "dead-end value $Q_D$")
    box(ax, 0.54, 0.38, 0.16, 0.58, "D: behaviour-anchored\npolicy\n"
        "$\\pi \\propto \\hat{\\pi}_b\\, e^{S/\\tau}$\non safe, covered states;\ndefer to the\n"
        "clinician elsewhere", fc=ORANGE_BG, ec=CAT[1])
    box(ax, 0.74, 0.50, 0.125, 0.46, "certificate\n(Theorems 1–2)\nselect on half A,\ncertify on half B",
        fc=ORANGE_BG, ec=CAT[1])
    box(ax, 0.90, 0.74, 0.10, 0.22, "deploy if\nbound ≥ 0", fc=AQUA_BG, ec=CAT[2])
    box(ax, 0.90, 0.38, 0.10, 0.28, "otherwise\nthe clinicians'\npolicy")
    box(ax, 0.15, 0.00, 0.85, 0.15, "evaluated once on MIMIC-IV test and eICU: WIS / FQE / WDR against the "
        "clinicians with the same estimator\n95 % CIs over patients and seeds  ·  safety  ·  subgroups  ·  "
        "audits", fs=6.4)
    for a in [(0.115, 0.78, 0.15, 0.78), (0.29, 0.875, 0.325, 0.875), (0.29, 0.66, 0.325, 0.62),
              (0.29, 0.58, 0.325, 0.33), (0.415, 0.79, 0.415, 0.73), (0.505, 0.62, 0.54, 0.67),
              (0.505, 0.33, 0.54, 0.47), (0.70, 0.73, 0.74, 0.73), (0.865, 0.85, 0.90, 0.85),
              (0.865, 0.58, 0.90, 0.52), (0.115, 0.075, 0.15, 0.075), (0.62, 0.38, 0.62, 0.15)]:
        arrow(ax, *a)
    save(fig, "fig1_system")


# ------------------------------------------------------------------ fig 2: certified deferral
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.15), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(a) one stay under certified deferral", loc="left")
    changed = {2, 6}
    for t in range(10):
        x = 0.02 + t * 0.097
        ax.add_patch(FancyBboxPatch((x, 0.62), 0.08, 0.20, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    fc=CAT[1] if t in changed else "#d9d8d3", ec="none", clip_on=False))
        ax.text(x + 0.04, 0.54, f"{t + 1}", ha="center", fontsize=6, color=INK2)
    ax.text(0.02, 0.88, "4-h dosing decisions of one ICU stay", fontsize=6.8)
    for y, fc, txt in ((0.36, "#d9d8d3", "deferred: the clinician decides, importance ratio = 1"),
                       (0.21, CAT[1], "covered, safe state with positive pessimistic advantage:\n"
                                      "the policy acts, ratio $\\leq e^{\\Delta_S/\\tau}/"
                                      "\\hat{\\pi}_b(\\mathcal{A}_{\\mathrm{safe}})$ (Lemma 2)")):
        ax.add_patch(FancyBboxPatch((0.02, y - 0.035), 0.035, 0.07, boxstyle="round,pad=0.002",
                                    fc=fc, ec="none", clip_on=False))
        ax.text(0.075, y, txt, fontsize=6.5, va="center")
    ax.text(0.02, 0.02, "trajectory weight = product over the $K$ = 2 changed decisions only",
            fontsize=6.5, color=INK2)

    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(b) the certificate", loc="left")
    box(ax, 0.00, 0.58, 0.29, 0.32, "candidates\n($\\tau$, $n_{\\min}$, margin,\n$\\kappa$, $\\delta_D$)",
        fs=6.3)
    box(ax, 0.355, 0.58, 0.29, 0.32, "half A:\nselect candidate\nand truncation $c$", fc=BLUE_BG, fs=6.3)
    box(ax, 0.71, 0.58, 0.29, 0.32, "half B: one 95 %\nbetting lower\nbound on the gain", fc=BLUE_BG, fs=6.3)
    box(ax, 0.355, 0.04, 0.29, 0.36, "bound ≥ 0 and\nA2 guard passes:\ndeploy", fc=AQUA_BG, ec=CAT[2], fs=6.3)
    box(ax, 0.71, 0.04, 0.29, 0.36, "otherwise:\nkeep the\nclinicians' policy", fs=6.3)
    for a in [(0.29, 0.74, 0.355, 0.74), (0.645, 0.74, 0.71, 0.74), (0.80, 0.58, 0.55, 0.40),
              (0.855, 0.58, 0.855, 0.40)]:
        arrow(ax, *a)
    ax.text(0.00, 0.22, "P(deployed policy\nworse) ≤ $\\delta$ = 0.05\n(Thm 1; Thm 2 with\n"
            "weights $\\times(1+\\eta)^{-K}$)", fontsize=6.2, color=INK2, va="center")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig2_certified_deferral")


# ------------------------------------------------------------------ fig 3: simulator
def fig3():
    mp, cp = RES / "simulator" / "methods.csv", RES / "simulator" / "certificate_grid.csv"
    if not (mp.exists() and cp.exists()):
        print("  fig3: simulator results missing")
        return
    M, C = pd.read_csv(mp), pd.read_csv(cp)
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.35), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    # (a) truth vs WDR estimate per method (dot plot; one axis: Δ mortality)
    order = ["clinicians", "bc", "ddqn", "cql_spec", "ours_ABC", "spibb", "D_tau30", "D_tau10",
             "D_tau5", "D_tau3", "D_tau2", "D_tau1"]
    labels = {"clinicians": "Clinicians", "bc": "Behaviour cloning", "ddqn": "Dueling DDQN",
              "cql_spec": "CQL", "ours_ABC": "+A+B+C", "spibb": "SPIBB", **{f"D_tau{t}": f"D, τ = {t}"
                                                                           for t in (30, 10, 5, 3, 2, 1)}}
    g = M.groupby("method").agg(true=("true_dMort_pp", "mean"), wdr=("WDR_dMort_pp", "median"),
                                ess=("ESS", "mean")).reindex(order)
    ax = axes[0]
    y = np.arange(len(g))[::-1]
    ax.scatter(g["true"], y, color=CAT[0], s=16, zorder=3, label="true (simulated patients)")
    reliable = g["ess"] >= 30
    ax.scatter(g["wdr"][reliable], y[reliable.values], facecolor=CAT[1], edgecolor=CAT[1], s=16,
               marker="D", zorder=3, label="WDR estimate")
    ax.scatter(g["wdr"][~reliable], y[~reliable.values], facecolor="none", edgecolor=CAT[1], s=16,
               marker="D", zorder=3, label="WDR, ESS < 30 †")
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[k] + (" †" if not r else "") for k, r in zip(g.index, reliable)])
    ax.set_xlim(-16, 22)
    ax.set_xlabel("Δ mortality vs clinicians (pp)")
    ax.set_title("(a) truth vs off-policy estimate", loc="left")
    ax.legend(loc="lower right", fontsize=6)
    # (b) power and (c) validity of the certificate: the final rule (s20) when available, else the
    #     'full' candidate family of s13
    fp = RES / "simulator_final" / "rules.csv"
    if fp.exists():
        f = pd.read_csv(fp)
        f = f[f["rule"] == "final"].copy()
        f["true_dMort_deployed_pp"] = f["true_dMort_deployed_pp"].fillna(0.0)
    else:
        f = C[C["family"] == "full"].copy()
    f["worse"] = f["certified"] & (f["true_dMort_deployed_pp"] > 0)
    agg = f.groupby(["eta", "n_cert"]).agg(power=("certified", "mean"), wrong=("worse", "mean"),
                                           n_cert_true=("certified", "sum"), reps=("rep", "nunique"))
    sizes = sorted(f["n_cert"].unique())
    etas = sorted(f["eta"].unique())
    for i, eta in enumerate(etas):
        gg = agg.loc[eta]
        lw = 1.4 if gg["power"].max() > 0 else 0.9
        axes[1].plot(gg.index, gg["power"], "o-", color=CAT[i], lw=lw, ms=3.5,
                     label=f"η = {eta:g}", zorder=3 + (gg["power"].max() > 0))
        off = 1 + 0.06 * (i - (len(etas) - 1) / 2)           # small dodge so every η stays visible
        axes[2].plot(gg.index * off, gg["wrong"], "o", color=CAT[i], ms=3.5, label=f"η = {eta:g}")
    from matplotlib.ticker import NullFormatter, NullLocator
    for ax, t, yl in ((axes[1], "(b) power", "share of datasets certified"),
                      (axes[2], "(c) validity", "share certified but truly worse")):
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{n / 1000:g}k" for n in sizes])
        ax.set_xlim(sizes[0] / 1.35, sizes[-1] * 1.35)
        ax.set_xlabel("stays used to certify")
        ax.set_ylabel(yl)
        ax.set_ylim(-0.04, 1.04)
        ax.set_title(t, loc="left")
    axes[2].axhline(0.05, ls="--", color=INK2, lw=0.7)
    axes[2].text(sizes[0] / 1.3, 0.085, "allowed: δ = 0.05", fontsize=6.3, color=INK2)
    n_c, n_w = int(agg["n_cert_true"].sum()), int(f["worse"].sum())
    axes[2].text(sizes[0] / 1.3, 0.55, f"{n_w} of {n_c} certificates\ndeployed a truly worse policy\n"
                 f"({int(f['rep'].nunique())} simulated datasets)", fontsize=6.3, color=INK)
    axes[1].legend(loc="upper left", fontsize=6, handlelength=1.5)
    never = [f"{e:g}" for e in etas if agg.loc[e]["power"].max() == 0]
    if never:
        axes[1].text(sizes[-1], 0.035, "η = " + " and ".join(never) + ": never certified", ha="right",
                     fontsize=6.2, color=INK2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_simulator")


# ------------------------------------------------------------------ fig 4: real-data frontier
def fig4():
    from matplotlib.ticker import FixedLocator, NullLocator
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 3.5), sharex=True,
                             gridspec_kw={"height_ratios": [2.1, 1]})
    for j, (split, title) in enumerate((("test", "(a) MIMIC-IV test"), ("eicu", "(b) eICU (external)"))):
        p = EVAL / f"summary_{split}.csv"
        if not p.exists():
            return
        s = pd.read_csv(p).set_index("method")
        fr = s[s.index.str.startswith("frontier_tau")].copy()
        fr["tau"] = fr.index.str.replace("frontier_tau", "").str.replace("p", ".").astype(float)
        fr = fr.sort_values("TV_clinician")
        x = 100 * fr["TV_clinician"]
        m, lo, hi = mort(fr, "rMort_WDR"), mort(fr, "rMort_WDR_lo"), mort(fr, "rMort_WDR_hi")
        ok = (fr["ESS"] >= 30).values
        out_of_range = (m.abs() > 14.5).values
        shown = m.clip(-14.5, 14.5)
        ax = axes[0, j]
        ax.fill_between(x, lo.clip(-14.5, 14.5), hi.clip(-14.5, 14.5), color=CAT[0], alpha=0.14, lw=0,
                        label="95 % CI (patients × seeds)")
        ax.plot(x, shown, "-", color=CAT[0], zorder=3)
        ax.scatter(x[ok], shown[ok], s=14, color=CAT[0], zorder=4, label="D at fixed τ (WDR)")
        ax.scatter(x[~ok], shown[~ok], s=14, facecolor="white", edgecolor=CAT[0], zorder=4,
                   label="ESS < 30: unreliable †")
        for xi, yi, mi, t, oor in zip(x, shown, m, fr["tau"], out_of_range):
            if oor:
                ax.annotate(f"τ = {t:g}: {mi:+.0f} pp †", (xi, yi), textcoords="offset points",
                            xytext=(-4, 5), ha="right", fontsize=6, color=INK2)
            elif t in (30, 5, 2, 1, 0.3):
                ax.annotate(f"τ = {t:g}", (xi, yi), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=6, color=INK2)
        if "ours_full" in s.index:
            o = s.loc["ours_full"]
            ax.errorbar([100 * o["TV_clinician"]], [100 * o["rMort_WDR"]],
                        yerr=[[100 * (o["rMort_WDR"] - o["rMort_WDR_lo"])],
                              [100 * (o["rMort_WDR_hi"] - o["rMort_WDR"])]],
                        fmt="s", color=CAT[1], ms=3.5, capsize=2, lw=1, zorder=5,
                        label="D, τ chosen on validation")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylim(-15, 15)
        ax.set_ylabel("Δ mortality vs clinicians (pp)")
        ax.set_title(title, loc="left")
        if j == 0:
            ax.legend(loc="lower left", fontsize=6)
        ax2 = axes[1, j]
        ax2.plot(x, fr["ESS"], "-", color=CAT[2])
        ax2.scatter(x[ok], fr["ESS"][ok], s=12, color=CAT[2], zorder=3)
        ax2.scatter(x[~ok], fr["ESS"][~ok], s=12, facecolor="white", edgecolor=CAT[2], zorder=3)
        ax2.axhline(30, ls="--", color=INK2, lw=0.7)
        ax2.set_yscale("log")
        ax2.set_ylabel("effective patients")
        ax2.set_xscale("log")
        ax2.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))
        ax2.xaxis.set_minor_locator(NullLocator())
        ax2.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax2.set_xlabel("clinicians' dosing probability moved elsewhere (%, log scale)")
        ax2.text(0.55, 36, "ESS = 30", fontsize=6, color=INK2)
    fig.tight_layout(h_pad=0.5, w_pad=1.5)
    save(fig, "fig4_frontier")


# ------------------------------------------------------------------ fig 5: forest plot
FOREST = [("ddqn", "Dueling DDQN [Raghu 2017]"), ("ai_clinician", "AI Clinician [Komorowski 2018]"),
          ("cql_spec", "CQL α = 0.1 [Kaushik 2022]"), ("factored_cql", "Factored CQL [Tang 2022]"),
          ("bcq", "Discrete BCQ"), ("iql", "Discrete IQL"), ("spibb", "SPIBB-DQN"),
          ("ours_gru", "+ GRU encoder"), ("ours_ens", "+ ensemble"), ("ours_A", "+ A"),
          ("ours_AB_bound", "+ A + B"), ("ours_ABC", "+ A + B + C"), ("ours_ABC_DE", "+ dead-end filter"),
          ("ours_full", "D (τ chosen on validation)"), ("ours_cert", "D certified (Thm 2; no certificate → clinicians)")]


def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.1), sharey=True)
    for j, (split, title) in enumerate((("test", "(a) MIMIC-IV test"), ("eicu", "(b) eICU (external)"))):
        p = EVAL / f"summary_{split}.csv"
        if not p.exists():
            return
        s = pd.read_csv(p).set_index("method")
        rows = [(k, lab) for k, lab in FOREST if k in s.index]
        y = np.arange(len(rows))[::-1]
        ax = axes[j]
        for yi, (k, lab) in zip(y, rows):
            r = s.loc[k]
            m, lo, hi = 100 * r["rMort_WDR"], 100 * r["rMort_WDR_lo"], 100 * r["rMort_WDR_hi"]
            ours = k.startswith("ours_full") or k == "ours_cert"
            color = CAT[1] if ours else (CAT[0] if k.startswith("ours") else NEUTRAL)
            ok = r["ESS"] >= 30
            ax.plot([max(lo, -30), min(hi, 30)], [yi, yi], color=color, lw=1.1)
            ax.scatter([m], [yi], s=18, zorder=3, facecolor=color if ok else "none", edgecolor=color)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlim(-30, 30)
        ax.set_xlabel("Δ mortality vs clinicians (pp, WDR, 95 % CI)")
        ax.set_title(title, loc="left")
        if j == 0:
            ax.set_yticks(y)
            ax.set_yticklabels([lab + ("" if s.loc[k, "ESS"] >= 30 else " †") for k, lab in rows])
    fig.text(0.99, 0.005, "hollow / †: ESS < 30, importance-sampling estimate unreliable; "
             "CIs clipped at ±30 pp", ha="right", fontsize=6, color=INK2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig5_forest")


# ------------------------------------------------------------------ fig 6: certified bounds
def fig6():
    vp = RES / "certification" / "frontier.csv"
    if not vp.exists():
        return
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.2))
    fr = pd.read_csv(vp)
    g = fr.groupby("tau")["mortality_change_ub_pp"]
    ax = axes[0]
    for seed, gg in fr.groupby("seed"):
        ax.plot(gg["tau"], gg["mortality_change_ub_pp"], color=NEUTRAL, lw=0.6, alpha=0.6)
    ax.plot(g.mean().index, g.mean().values, "o-", color=CAT[0], label="mean of 5 seeds")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xscale("log")
    taus = sorted(fr["tau"].unique())
    ax.set_xticks(taus)
    ax.set_xticklabels([f"{t:g}" for t in taus])
    ax.minorticks_off()
    ax.set_xlabel("anchoring temperature τ")
    ax.set_ylabel("certified bound on Δ mortality (pp)")
    ax.set_title("(a) validation half B (1,519 stays, η = 0.05)", loc="left")
    ax.legend(fontsize=6)
    ax = axes[1]
    gp = RES / "crossfit_diagnostic" / "guard_inversion.csv"
    if gp.exists():
        g = pd.read_csv(gp)
        lo, hi = g["eta_L_prereg"].min(), g["eta_L_prereg"].max()
        ax.axhspan(lo, hi, color=CAT[1], alpha=0.18, lw=0)
        ax.text(2.45, (lo + hi) / 2, "clinician-model error\nestablished by the data\n"
                f"($\\eta_L$ = {lo:.3f}–{hi:.3f}, 95 %)", ha="right", va="center", fontsize=6, color=INK)
        c3 = g[(g["amendment"].astype(str) == "3") & g["certified"]]
        etas = [0.01, 0.02, 0.05]
        for i, eta in enumerate(etas):
            gg = c3[np.isclose(c3["eta"], eta)].sort_values(["fold", "seed"])
            x = i + np.linspace(-0.18, 0.18, max(len(gg), 1))[:len(gg)]
            deferring = (gg["changed_per_stay"] < 1).to_numpy()
            ax.scatter(x[~deferring], gg["eta_star"][~deferring], s=16, color=CAT[0], zorder=3,
                       label="policy changes ≈ every decision" if i == 0 else None)
            ax.scatter(x[deferring], gg["eta_star"][deferring], s=22, marker="D", color=CAT[2], zorder=3,
                       label="policy defers 95 % of decisions" if i == 1 else None)
            ax.plot([i - 0.3, i + 0.3], [eta, eta], color=INK2, lw=0.7, ls=":")
        ax.set_xticks(range(len(etas)))
        ax.set_xticklabels([f"η = {e:g}" + (" (primary)" if e == 0.02 else "") for e in etas])
        ax.set_xlim(-0.5, len(etas) - 0.5)
        ax.set_ylim(0, max(0.09, hi + 0.008))
        ax.set_ylabel("robustness value η* of the certificate")
        ax.set_title("(b) cross-fitted certificates (Amendment 3) vs model error", loc="left")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.76), fontsize=6, handletextpad=0.3,
                  title="certificates", title_fontsize=6)
        ax.text(0.01, 0.02, "dotted: η used; Amendment 2 certified 0 / 10 (guard blocked all)",
                transform=ax.transAxes, fontsize=6, color=INK2)
    else:
        ax.axis("off")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig6_certificates")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
