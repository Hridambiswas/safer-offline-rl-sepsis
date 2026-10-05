"""
Step 09 — Results report, TOPSIS ranking and paper assets (runs last).

  - main tables per split: estimated mortality, Δ vs clinicians [95 % CI] (same estimator),
    ESS (flagged below evaluation.min_ess), safety
  - deviation–benefit frontier of Contribution D (fixed τ, descriptive)
  - TOPSIS (config weights), TOPSIS (equal weights), SMAA rank acceptability
  - figures: Δ-mortality forest plots, TOPSIS + SMAA, dose heatmaps, mechanism of
    Contribution A, coverage of Contribution B, dose prior of Contribution C,
    deferral of Contribution D, subgroup forest plot
  - collects concordance (s10) and audit (s11) results
  - every table also written to paper/tables, key figures copied to paper/figures

Outputs: results/<dataset>/REPORT.md, results/<dataset>/topsis_*.csv, paper/
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.q_learning import density_alpha, dose_distance  # noqa: E402
from rlsepsis.config import PROJECT_ROOT, load_config, path  # noqa: E402
from rlsepsis.eval.safety import smaa, topsis  # noqa: E402
from rlsepsis.io import load_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s07_train_policies import METHODS  # noqa: E402

SPLITS = {"test": "MIMIC-IV test", "eicu": "eICU-CRD external (quality-filtered)",
          "eicu_all": "eICU-CRD external (all hospitals)"}
GROUP_COLORS = {"Naive": "#9e9e9e", "Clinicians": "#5f6b73", "Imitation": "#8d7b68",
                "Prior work": "#2a6f97", "Ours (ablation)": "#e0a458", "Ours": "#c0392b"}
MAIN_GROUPS = set(GROUP_COLORS)                 # the frontier has its own section


def pct_ci(row, k):
    return (f"{100 * row[k]:+.2f} [{100 * row[k + '_lo']:+.2f}, {100 * row[k + '_hi']:+.2f}]")


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    res = path(cfg, "results", ds)
    fig = path(cfg, "figures", ds, "results")
    ptab = PROJECT_ROOT / "paper" / ds / "tables"
    pfig = PROJECT_ROOT / "paper" / ds / "figures"
    ptab.mkdir(parents=True, exist_ok=True)
    pfig.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    crit = cfg["topsis"]["criteria"]
    equal = {k: [1.0, v[1]] for k, v in crit.items()}
    no_ess = {k: v for k, v in crit.items() if k != "ESS"}

    min_ess = cfg["evaluation"]["min_ess"]
    report = ["# RL Sepsis Treatment — results", "",
              f"Dataset: **{ds}** — MIMIC-IV v3.1 development (70/10/20 by patient), eICU-CRD v2.0 "
              "external validation. Values are off-policy estimates of the undiscounted outcome, "
              "converted to **estimated mortality**. **Δ** is the paired difference to the "
              "clinicians' policy π̂_b evaluated with the **same estimator** on identical bootstrap "
              "resamples, which cancels the bias the estimators share (negative = fewer deaths). "
              "Point estimates are means over 5 seeds; the 95 % CIs combine patient resampling with "
              "the spread between seeds (FQE re-fits and training randomness; Student-t, K − 1 d.f.), "
              "so they include the estimators' re-fit noise. The difference to the observed "
              "mortality is in "
              "`evaluation/summary_<split>.csv` (dMort_*).", "",
              f"† ESS < {min_ess}: WIS and WDR rest on very few patients and are unreliable; read the "
              "FQE column for these methods (model-based, no importance weights).", ""]
    cohort = res / "cohort_summary.csv"
    if cohort.exists():
        report += ["## Cohorts", "", pd.read_csv(cohort).to_markdown(index=False), ""]

    policies_log = {}
    for key in METHODS:
        logs = [json.loads(p.read_text()) for p in (res / "policies" / key).glob("seed*.json")]
        if logs:
            policies_log[key] = logs

    frontier = {}
    for split, title in SPLITS.items():
        sp = res / "evaluation" / f"summary_{split}.csv"
        if not sp.exists():
            continue
        s_all = pd.read_csv(sp).set_index("label")
        frontier[split] = s_all
        s = s_all[s_all["group"].isin(MAIN_GROUPS)]

        # ---------------- main table ----------------
        tab = pd.DataFrame({
            "Group": s["group"],
            "Est. mortality % (WDR)": (100 * s["Mort_WDR"]).round(2),
            "Δ mortality % WDR [95% CI]": s.apply(lambda r: pct_ci(r, "rMort_WDR"), axis=1),
            "Δ mortality % FQE [95% CI]": s.apply(lambda r: pct_ci(r, "rMort_FQE"), axis=1),
            "P(better) WDR": s["P_better_rWDR"].round(3),
            "ESS": s["ESS"].map(lambda e: f"{e:.1f}" + (" †" if not e >= min_ess else "")),
            "Moved from clinicians": s["TV_clinician"].round(3),
            "OOD": s["OOD_rate"].round(3),
            "Extreme dose": s["Extreme_dose_rate"].round(3),
            "Dead-end": s["Deadend_rate"].round(3),
            "Dose distance": s["Dose_distance"].round(2),
            "Seeds": s["n_seeds"],
        })
        tab.to_csv(ptab / f"table_main_{split}.csv")
        observed = 100 * s["Mort_Observed"].iloc[0]
        report += [f"## {title}", "",
                   f"Clinicians' observed mortality: **{observed:.2f} %** "
                   f"(n = {int(pd.read_csv(res / 'evaluation' / 'all_runs.csv').query('split == @split')['N'].iloc[0]):,})", "",
                   tab.to_markdown(), ""]

        # ---------------- TOPSIS / SMAA ----------------
        t = topsis(s, crit)
        t.insert(0, "group", s["group"].reindex(t.index))
        t.to_csv(res / f"topsis_{split}.csv")
        te = topsis(s, equal)
        tn = topsis(s, no_ess)
        sm = smaa(s, crit, n=cfg["topsis"]["smaa_samples"])
        sm.to_csv(res / f"smaa_{split}.csv")
        rank = pd.DataFrame({"TOPSIS score": t["TOPSIS_score"], "Rank (config weights)": t["Rank"],
                             "Rank (equal weights)": te["Rank"].reindex(t.index),
                             "Rank (without ESS)": tn["Rank"].reindex(t.index),
                             "SMAA rank-1 acceptability": sm["rank1_acceptability"].reindex(t.index),
                             "SMAA mean rank": sm["mean_rank"].reindex(t.index)})
        rank.to_csv(ptab / f"table_topsis_{split}.csv")
        report += ["### TOPSIS ranking and robustness", "", rank.round(3).to_markdown(), ""]

        plt.figure(figsize=(8, 0.38 * len(t) + 1))
        colors = [GROUP_COLORS.get(g, "#555") for g in t["group"]]
        plt.barh(t.index[::-1], t["TOPSIS_score"][::-1], color=colors[::-1])
        plt.xlabel("TOPSIS closeness to the ideal solution (higher is better)")
        plt.title(f"TOPSIS ranking — {title}")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
        plt.legend(handles, GROUP_COLORS.keys(), loc="lower right", fontsize=8)
        plt.tight_layout()
        plt.savefig(fig / f"topsis_{split}.png", dpi=200)
        plt.close()

        # ---------------- Δ mortality forest plot ----------------
        fig_, axes = plt.subplots(1, 2, figsize=(14, 0.4 * len(s) + 1.5), sharey=True)
        for ax, k in zip(axes, ["WDR", "FQE"]):
            y = np.arange(len(s))[::-1]
            mid = 100 * s[f"rMort_{k}"]
            lo, hi = 100 * s[f"rMort_{k}_lo"], 100 * s[f"rMort_{k}_hi"]
            ax.errorbar(mid, y, xerr=[mid - lo, hi - mid], fmt="none", ecolor="#999", capsize=2)
            ax.scatter(mid, y, c=[GROUP_COLORS.get(g, "#555") for g in s["group"]], zorder=3)
            ax.axvline(0, ls="--", c="k", lw=1)
            ax.set_yticks(y)
            ax.set_yticklabels(s.index)
            ax.set_xlabel(f"Δ estimated mortality vs clinicians, % ({k}); < 0 = fewer deaths")
        fig_.suptitle(f"Estimated effect on mortality (95 % CI) — {title}")
        plt.tight_layout()
        plt.savefig(fig / f"delta_mortality_{split}.png", dpi=200)
        plt.close()

    # ---------------- Contribution D: deferral and certification ----------------
    pib = {sp: np.load(path(cfg, "processed", ds) / f"pib_{sp}.npy") for sp in SPLITS}
    dsplit = {sp: load_split(cfg, sp) for sp in SPLITS}

    def changed_vs_model(key, seed, sp):
        """Share of decisions whose recommended dose differs from the clinician MODEL's most
        likely dose (what the policy itself changes; ≠ clinician's charted dose also counts
        the clinician model's own top-1 errors)."""
        f = res / "policies" / key / f"seed{seed}.npz"
        if not f.exists():
            return np.nan
        v = dsplit[sp]["valid"] > 0
        return float((np.load(f)[f"act_{sp}"] != pib[sp].argmax(-1))[v].mean())

    if "ours_full" in policies_log:
        rows = []
        for lg in policies_log["ours_full"]:
            rows.append({"seed": lg["seed"], "tau": lg.get("tau"), "n_min": lg.get("n_min"),
                         "kappa": lg.get("kappa"), "delta": lg.get("delta"),
                         **{f"defer_{sp}": lg.get(f"defer_rate_{sp}") for sp in SPLITS},
                         **{f"changed_vs_model_{sp}": changed_vs_model("ours_full", lg["seed"], sp)
                            for sp in SPLITS}})
        dtab = pd.DataFrame(rows).sort_values("seed")
        dtab.to_csv(ptab / "table_deferral.csv", index=False)
        report += ["## Contribution D — certified deferral", "",
                   "Share of decisions deferred to the clinician, and share of decisions whose "
                   "recommended dose differs from the clinician model's most likely dose:", "",
                   dtab.round(3).to_markdown(index=False), ""]

    # ---------------- Contribution D: deviation–benefit frontier ----------------
    for split in ("test", "eicu"):
        if split not in frontier:
            continue
        f_all = frontier[split]
        fr = f_all[f_all["group"] == "Frontier"].copy()
        if fr.empty:
            continue
        fr["tau"] = fr["method"].map(lambda k: METHODS[k]["fixed_tau"])
        fr = fr.sort_values("tau", ascending=False)
        ftab = pd.DataFrame({
            "τ": fr["tau"],
            "Moved from clinicians": fr["TV_clinician"].round(3),
            "ESS": fr["ESS"].map(lambda e: f"{e:.1f}" + (" †" if not e >= min_ess else "")),
            "Δ mortality % WDR [95% CI]": fr.apply(lambda r: pct_ci(r, "rMort_WDR"), axis=1),
            "Δ mortality % FQE [95% CI]": fr.apply(lambda r: pct_ci(r, "rMort_FQE"), axis=1),
            "OOD": fr["OOD_rate"].round(3),
            "Dead-end": fr["Deadend_rate"].round(3),
        }).set_index("τ")
        ftab.to_csv(ptab / f"table_frontier_{split}.csv")
        sel = ", ".join(f"{lg['tau']:g}" for lg in sorted(policies_log.get("ours_full", []),
                                                          key=lambda x: x["seed"]))
        report += [f"## Contribution D — deviation–benefit frontier ({SPLITS[split]})", "",
                   "The final method with κ, δ and n_min as selected on validation, at fixed "
                   "temperatures τ (smaller τ = further from the clinicians). Descriptive only: "
                   f"τ is selected on validation (selected per seed: {sel}); this table is never "
                   "used for selection.", "", ftab.to_markdown(), ""]

        fig_, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        ours = f_all.loc[f_all["method"] == "ours_full"]
        for ax, k in zip(axes, ["WDR", "FQE"]):
            x = 100 * fr["TV_clinician"]
            mid = 100 * fr[f"rMort_{k}"]
            lo, hi = 100 * fr[f"rMort_{k}_lo"], 100 * fr[f"rMort_{k}_hi"]
            ax.errorbar(x, mid, yerr=[mid - lo, hi - mid], fmt="o-", color="#e0a458",
                        ecolor="#bbb", capsize=3, label="fixed τ")
            for xi, yi, t in zip(x, mid, fr["tau"]):
                ax.annotate(f"τ={t:g}", (xi, yi), textcoords="offset points", xytext=(4, 6),
                            fontsize=7)
            if len(ours):
                o = ours.iloc[0]
                ax.errorbar([100 * o["TV_clinician"]], [100 * o[f"rMort_{k}"]],
                            yerr=[[100 * (o[f"rMort_{k}"] - o[f"rMort_{k}_lo"])],
                                  [100 * (o[f"rMort_{k}_hi"] - o[f"rMort_{k}"])]],
                            fmt="*", ms=13, color="#c0392b", capsize=3,
                            label="Ours (final, τ selected on validation)")
            ax.axhline(0, ls="--", c="k", lw=1)
            ax.set_xlabel("Clinicians' dosing probability moved elsewhere, % (TV distance)")
            ax.set_title(k)
        axes[0].set_ylabel("Δ estimated mortality vs clinicians, % (< 0 = fewer deaths)")
        axes[0].legend(fontsize=8)
        fig_.suptitle(f"Contribution D: how far from the clinicians can the data certify? — "
                      f"{SPLITS[split]}")
        plt.tight_layout()
        plt.savefig(fig / f"frontier_{split}.png", dpi=200)
        plt.close()

    # ---------------- Contribution D: high-confidence certificate (Theorem 1, s12) ----------
    cp_ = res / "certification" / "certificates.csv"
    if cp_.exists():
        ce = pd.read_csv(cp_).sort_values("seed")
        ctab = pd.DataFrame({
            "seed": ce["seed"], "τ": ce["tau"], "n_min": ce["n_min"].round(0),
            "margin": ce["margin"].round(3) if "margin" in ce else np.nan, "κ": ce["kappa"],
            "δ (dead-end)": ce["delta"], "truncation c": ce["c"],
            "changed decisions / stay": ce["mean_changed_steps_val"].round(2)
            if "mean_changed_steps_val" in ce else np.nan,
            f"robust bound (η = {ce['eta0'].iloc[0] if 'eta0' in ce else 0:g}): Δ mortality ≤ (pp)":
                ce["mortality_change_ub_pp"].round(2),
            "η = 0 bound (pp)": (-100 * ce["lb_value_eta0"] / 30).round(2)
            if "lb_value_eta0" in ce else np.nan,
            "A2 guard E[min(w,c)] LB": ce["weight_mean_lb"].round(3) if "weight_mean_lb" in ce else np.nan,
            "robustness η*": ce["robustness_eta"].round(3) if "robustness_eta" in ce else np.nan,
            "certified": ce["certified"].map({True: "yes", False: "no → clinicians"}),
            **{f"deferred ({s})": ce[f"defer_rate_{s}"].round(3) for s in ("test", "eicu")
               if f"defer_rate_{s}" in ce}})
        ctab.to_csv(ptab / "table_certificates.csv", index=False)
        conf = 1 - float(ce["conf_delta"].iloc[0])
        report += ["## Contribution D — high-confidence certificate (Theorem 1)", "",
                   f"Per seed: candidates (τ × n_min × margin × κ × δ, {int(ce['n_candidates'].iloc[0])} in "
                   f"total) selected on half A of the validation split ({int(ce['n_A'].iloc[0]):,} "
                   f"stays), one {conf:.0%} lower bound on the improvement over the clinicians on "
                   f"half B ({int(ce['n_B'].iloc[0]):,} stays, {ce['bound'].iloc[0]} bound). A seed is "
                   "certified when the robust bound (Theorem 2) is ≥ 0 and the A2 guard is not falsified; otherwise the "
                   "clinicians' policy is deployed. Pre-registered: docs/paper/analysis_plan_G4.md.", "",
                   ctab.to_markdown(index=False), ""]
        frp = res / "certification" / "frontier.csv"
        if frp.exists():
            fr = pd.read_csv(frp)
            ftab = fr.groupby("tau").agg(
                **{"certified bound, mean (pp)": ("mortality_change_ub_pp", "mean"),
                   "best seed (pp)": ("mortality_change_ub_pp", "min"),
                   "worst seed (pp)": ("mortality_change_ub_pp", "max"),
                   "trajectories changed": ("share_trajectories_changed", "mean")}).round(3)
            ftab.to_csv(ptab / "table_certified_frontier.csv")
            report += ["### Certified frontier (validation half B; descriptive)", "",
                       "For each τ, the half-B bound of the candidate chosen on half A within that τ "
                       "(upper bound on the mortality change; < 0 = guaranteed reduction). Only the "
                       "overall selection above is a certificate.", "", ftab.to_markdown(), ""]

    # ---------------- Contribution A: mechanism (vasopressor starts under Eq. 1 vs Eq. 5) ----
    d = load_split(cfg, "test")
    valid = d["valid"] > 0
    hypot = valid & (d["map"] < 65) & (d["vaso_prev"] == 0)
    mech = []
    for key, lab in [("clinicians", "Clinicians"), ("ours_ens", "Ensemble CQL, Eq. 1 reward"),
                     ("ours_A", "Ensemble CQL, Eq. 5 reward (A)")]:
        for f in sorted((res / "policies" / key).glob("seed*.npz")):
            a = np.load(f)["act_test"]
            mech.append({"policy": lab, "seed": f.stem,
                         "vasopressor start when MAP < 65 (no prior vasopressor)":
                             float((a[hypot] // 5 > 0).mean()),
                         "vasopressor use overall": float((a[valid] // 5 > 0).mean())})
    if mech:
        mt = pd.DataFrame(mech).groupby("policy").mean(numeric_only=True)
        mt.to_csv(ptab / "table_mechanism_A.csv")
        report += ["## Contribution A — reward mechanism", "",
                   "Eq. 1 penalises any SOFA increase, and cardiovascular SOFA counts vasopressor "
                   "use, so the original reward mechanically discourages starting vasopressors. "
                   "Potential-based shaping (Eq. 5) cannot change the optimal policy:", "",
                   mt.round(3).to_markdown(), ""]
        ra = res / "features" / "reward_analysis.csv"
        if ra.exists():
            report += [pd.read_csv(ra).to_markdown(index=False), ""]

    # ---------------- Contribution B: coverage vs caution ----------------
    nh = np.load(path(cfg, "processed", ds) / "nhat_train.npy")
    n = nh[load_split(cfg, "train")["valid"] > 0]
    a = density_alpha(n, cfg)
    plt.figure(figsize=(6, 4))
    plt.scatter(np.log10(n / n.mean()), a, s=2, alpha=0.15, color="#c0392b")
    plt.axhline(cfg["cql"]["alpha0"], ls="--", c="k", lw=1, label="global α0")
    plt.xlabel("Data coverage around the state, log10(n_hat / mean n_hat)")
    plt.ylabel("caution α(s)")
    plt.title("Contribution B: more caution where data are scarce (MIMIC-IV train)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig / "contribution_B_alpha_vs_coverage.png", dpi=200)
    plt.close()

    # ---------------- Contribution C: dose prior ----------------
    D = dose_distance(cfg["cql"]["lambda_fluid"], cfg["cql"]["lambda_vaso"])
    a0 = 1 * 5 + 2
    share = np.exp(D[a0]) / np.exp(D[a0]).sum() * 100
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(share.reshape(5, 5), annot=True, fmt=".1f", cmap="Reds",
                xticklabels=[f"F{i}" for i in range(5)], yticklabels=[f"V{i}" for i in range(5)])
    plt.title("Contribution C: share (%) of conservative push-down\n(clinician dose F2, V1)")
    plt.tight_layout()
    plt.savefig(fig / "contribution_C_dose_prior.png", dpi=200)
    plt.close()

    # ---------------- dose heatmaps: clinicians vs ours ----------------
    full = res / "policies" / "ours_full" / "seed0.npz"
    if full.exists():
        fig_, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, act, ttl in [(axes[0], d["a"], "Clinicians"),
                             (axes[1], np.load(full)["act_test"], "Ours (final)")]:
            grid = np.zeros((5, 5))
            np.add.at(grid, (act[valid] // 5, act[valid] % 5), 1)
            sns.heatmap(100 * grid / grid.sum(), annot=True, fmt=".1f", cmap="Blues", ax=ax,
                        cbar=False, xticklabels=[f"F{i}" for i in range(5)],
                        yticklabels=[f"V{i}" for i in range(5)])
            ax.set_title(f"{ttl} — MIMIC-IV test (%)")
        plt.tight_layout()
        plt.savefig(fig / "dose_heatmap_clinician_vs_ours.png", dpi=200)
        plt.close()

    # ---------------- subgroups (ours_full) ----------------
    for split in ("test", "eicu"):
        sg_p = res / "evaluation" / f"subgroups_{split}.csv"
        if not sg_p.exists():
            continue
        sg = pd.read_csv(sg_p)
        sg = sg[(sg["method"] == "ours_full") & ~sg["subgroup"].str.startswith("Hospital")]
        if sg.empty:
            continue
        sg.to_csv(ptab / f"table_subgroups_{split}.csv", index=False)
        fig_, axes = plt.subplots(1, 2, figsize=(12, 0.35 * len(sg) + 1.2), sharey=True)
        y = np.arange(len(sg))[::-1]
        for ax, k in zip(axes, ["WDR", "FQE"]):
            mid = 100 * sg[f"rMort_{k}"]
            lo, hi = 100 * sg[f"rMort_{k}_lo"], 100 * sg[f"rMort_{k}_hi"]
            ax.errorbar(mid, y, xerr=[mid - lo, hi - mid], fmt="o", color="#c0392b",
                        ecolor="#999", capsize=2)
            ax.axvline(0, ls="--", c="k", lw=1)
            ax.set_xlabel(f"Δ estimated mortality vs clinicians, % ({k}, 95 % CI)")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels([f"{g} (n={n})" for g, n in zip(sg["subgroup"], sg["n"])],
                                fontsize=8)
        fig_.suptitle(f"Subgroup consistency, Ours (final) — {SPLITS[split]}")
        plt.tight_layout()
        plt.savefig(fig / f"subgroups_{split}.png", dpi=200)
        plt.close()
        stab = pd.DataFrame({
            "subgroup": sg["subgroup"], "n": sg["n"],
            "Observed mortality %": (100 * sg["Mort_Observed"]).round(2),
            "Δ mortality % WDR [95% CI]": sg.apply(lambda r: pct_ci(r, "rMort_WDR"), axis=1),
            "Δ mortality % FQE [95% CI]": sg.apply(lambda r: pct_ci(r, "rMort_FQE"), axis=1)})
        report += [f"## Subgroups — {SPLITS[split]} (Ours, final)", "",
                   "95 % CIs resample patients within the subgroup and include the spread between "
                   "seeds. Subgroups "
                   "were not pre-specified as hypotheses: treat a single subgroup whose CI excludes "
                   "0 as hypothesis-generating (≈ 20 subgroups → about one by chance).", "",
                   stab.to_markdown(index=False), ""]
        hosp = pd.read_csv(sg_p)
        hosp = hosp[(hosp["method"] == "ours_full") & hosp["subgroup"].str.startswith("Hospital")]
        if len(hosp):
            report += [f"Hospitals with ≥ 30 stays: {len(hosp)}; Δ estimated mortality < 0 in "
                       f"{(hosp['rMort_WDR'] < 0).mean():.0%} of them; CI excludes 0 in "
                       f"{((hosp['rMort_WDR_hi'] < 0) | (hosp['rMort_WDR_lo'] > 0)).mean():.0%}.",
                       ""]

    # ---------------- concordance and audits ----------------
    cp = res / "concordance" / "concordance.csv"
    if cp.exists():
        c = pd.read_csv(cp)
        ct = (c[c["concordance"] == "exact"].groupby(["split", "label"])
              [["OR", "OR_lo", "OR_hi", "E_value", "concordant_share"]].median())
        ct.to_csv(ptab / "table_concordance.csv")
        report += ["## Concordance analysis (OVISS-style)",
                   "Adjusted OR of death for 4-h steps in which the clinician's dose matched the "
                   "policy (IPTW, doubly robust, cluster-robust; median over seeds). OR < 1 means "
                   "matching the policy was associated with lower mortality.", "",
                   ct.round(3).to_markdown(), ""]
        pp = res / "concordance" / "placebo.csv"
        if pp.exists():
            pl = pd.read_csv(pp).groupby(["split", "method"])["OR"].median()
            report += ["Falsification (shuffled recommendations, expected OR ≈ 1): " +
                       ", ".join(f"{k[1]} ({k[0]}) {v:.2f}" for k, v in pl.items()), ""]
    ap = res / "audit" / "audit.csv"
    if ap.exists():
        au = pd.read_csv(ap)
        at = au.pivot_table(index="label", columns="perturbation", values="pass_rate")
        at["mean pass rate"] = at.mean(1)
        rt = au.pivot_table(index="label", columns="perturbation", values="response_rate")
        at.to_csv(ptab / "table_audit_pass.csv")
        rt.to_csv(ptab / "table_audit_response.csv")
        report += ["## Guideline-anchored counterfactual audits", "",
                   "Pass rate (no guideline-contradicting change):", "",
                   at.round(3).sort_values("mean pass rate", ascending=False).to_markdown(), "",
                   "Appropriate-response rate:", "", rt.round(3).to_markdown(), ""]

    report += ["## Notes", "",
               "- Off-policy estimates are not proof of clinical benefit (blueprint Sect. 14).",
               "- A method is 'better' only if confidence intervals separate and safety is not worse.",
               "- Prior-work methods are re-implemented and trained on the identical cohort, features, "
               "actions and splits; numbers are not copied from the original papers.",
               "- All hyperparameters and checkpoints were selected on the validation split; the test "
               "and eICU sets were evaluated once."]
    (res / "REPORT.md").write_text("\n".join(report), encoding="utf-8")

    for f in fig.glob("*.png"):
        shutil.copy2(f, pfig / f.name)
    for sub in ("eda", "features", "encoder"):
        for f in (fig.parent / sub).glob("*.png"):
            shutil.copy2(f, pfig / f"{sub}_{f.name}")
    print(f"✓ report -> {res / 'REPORT.md'}\n✓ paper assets -> {ptab.parent}")


if __name__ == "__main__":
    main()
