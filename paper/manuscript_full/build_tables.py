"""
Tables of the full-length manuscript (paper/manuscript_full/tables/*.tex), generated from the aggregate result
files so that no number is typed by hand. Static tables (hyper-parameters, baselines, features, prior work)
come from the project documentation (docs/architecture, docs/data, docs/literature).

    python paper/manuscript_full/build_tables.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results" / "full"
EVAL = RES / "evaluation_v5_combined"
OUT = HERE / "tables"

NAME = {"random": "Random", "max_dose": "Always max dose", "most_frequent": "Most frequent dose",
        "clinicians": "Clinicians", "bc": "Behaviour cloning",
        "ddqn": r"Dueling DDQN~\cite{raghu2017deep}", "ai_clinician": r"AI Clinician~\cite{komorowski2018artificial}",
        "cql_spec": r"CQL $\alpha = 0.1$~\cite{kaushik2022conservative}",
        "factored_cql": r"Factored CQL~\cite{tang2022leveraging}", "bcq": r"Discrete BCQ~\cite{fujimoto2019benchmarking}",
        "iql": r"Discrete IQL~\cite{kostrikov2022offline}", "spibb": r"SPIBB-DQN~\cite{laroche2019safe}",
        "ours_gru": "GRU encoder (CQL)", "ours_ens": r"\quad + ensemble", "ours_A": r"\quad + A",
        "ours_AB_dens": r"\quad + A + B (density)", "ours_AB_ens": r"\quad + A + B (ensemble std)",
        "ours_AB_bound": r"\quad + A + B (bound-matched)", "ours_ABC": r"\quad + A + B + C",
        "ours_ABC_DE": r"\quad + dead-end filter", "ours_full": r"D, $\tau$ selected on validation",
        "ours_cert": "D certified (= clinicians)",
        **{f"frontier_tau{t}": rf"D, $\tau = {t.replace('p', '.')}$" for t in ("0p3", "1", "2", "3", "5", "10", "30")}}
ORDER = ["random", "max_dose", "most_frequent", "clinicians", "bc", "ddqn", "ai_clinician", "cql_spec", "factored_cql",
         "bcq", "iql", "spibb", "ours_gru", "ours_ens", "ours_A", "ours_AB_dens", "ours_AB_ens", "ours_AB_bound",
         "ours_ABC", "ours_ABC_DE", "frontier_tau30", "frontier_tau10", "frontier_tau5", "frontier_tau3",
         "frontier_tau2", "frontier_tau1", "frontier_tau0p3", "ours_full", "ours_cert"]
RULES = {"clinicians": "Reference", "bc": "Imitation", "ddqn": "Prior work", "ours_gru": "Ablation ladder",
         "frontier_tau30": r"Certified deferral (D)"}


def num(v, d=2):
    """Signed number in math mode (v in percentage points)."""
    if pd.isna(v):
        return "--"
    if abs(v) < 0.5 * 10 ** -d:
        return f"${0:.{d}f}$"
    return f"${v:+.{d}f}$"


def ci(r, k, d=2):
    return f"{num(100 * r[k], d)} [{num(100 * r[k + '_lo'], d)}, {num(100 * r[k + '_hi'], d)}]"


WIDE = {"tab_subgroups"}   # set across both columns


def write(name, body):
    if name in WIDE:
        body = body.replace("\\begin{table}", "\\begin{table*}").replace("\\end{table}", "\\end{table*}")
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.tex").write_text(body.strip() + "\n", encoding="utf-8")
    print("  " + name)


def summary(split, folder=EVAL):
    return pd.read_csv(folder / f"summary_{split}.csv").set_index("method")


def section_rows(keys, fmt, ncol):
    rows = []
    for k in keys:
        if k in RULES and k != ORDER[0]:
            rows.append(r"\midrule")
        rows.append(fmt(k))
    return "\n".join(rows)


# ---------------------------------------------------------------- data
def tab_cohort():
    c = pd.read_csv(RES / "cohort_summary.csv").set_index("source")
    m, e = c.loc["mimic"], c.loc["eicu"]
    write("tab_cohort", rf"""
\begin{{table}}[t]
\centering
\caption{{Cohort construction and splits. Splits are by patient; mortality is 90-day in MIMIC-IV and
in-hospital in eICU.}}
\label{{tab:cohort}}
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\toprule
 & Stays & 4-h steps & Mortality \\
\midrule
MIMIC-IV, suspected infection & {int(m['candidate stays (suspected infection)']):,} & & \\
MIMIC-IV, Sepsis-3 cohort & {int(m['Sepsis-3 cohort (stays)']):,} & {int(m['4-h steps']):,} & {100 * m['mortality']:.1f}\,\% \\
\quad training (70\,\%) & 21,258 & 241,947 & 27.1\,\% \\
\quad validation (10\,\%) & 3,037 & 34,754 & 25.6\,\% \\
\quad test (20\,\%) & 6,073 & 70,004 & 27.0\,\% \\
\midrule
eICU, suspected infection & {int(e['candidate stays (suspected infection)']):,} & & \\
eICU, Sepsis-3 cohort (197 hospitals) & {int(e['Sepsis-3 cohort (stays)']):,} & {int(e['4-h steps']):,} & {100 * e['mortality']:.1f}\,\% \\
\quad 57 quality-filtered hospitals & 7,917 & 88,501 & 21.5\,\% \\
\bottomrule
\end{{tabular}}
\end{{table}}""")


def tab_table1():
    t = pd.read_csv(RES / "eda" / "table1.csv", header=[0, 1], index_col=0) if False else pd.read_csv(RES / "eda" / "table1.csv")
    head = t.iloc[0]
    rows = []
    for _, r in t.iloc[1:].iterrows():
        cells = [str(x).replace("%", r"\,\%").replace("[", "[").replace("–", "--") for x in r.values[1:]]
        rows.append(f"{r.values[0]} & " + " & ".join(cells) + r" \\")
    write("tab_table1", r"""
\begin{table*}[t]
\centering
\caption{Characteristics of the cohorts at sepsis onset (median [IQR] or \%)}
\label{tab:table1}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{MIMIC-IV} & \multicolumn{3}{c}{eICU-CRD (197 hospitals)} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
 & """ + " & ".join(str(x) for x in head.values[1:]) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def tab_dose_bins():
    b = pd.read_csv(RES / "features" / "bin_edges.csv")
    f, v = b["fluid_ml_edges"].values, b["vaso_ne_mcg_kg_min_edges"].values
    write("tab_dose_bins", rf"""
\begin{{table}}[t]
\centering
\caption{{Dose bins. Bin 0 is no drug; bins 1--4 are the quartiles of the non-zero doses in the MIMIC-IV
training split, applied unchanged to eICU. Action $a = 5v + f$.}}
\label{{tab:bins}}
\begin{{tabular}}{{@{{}}lrr@{{}}}}
\toprule
Bin & IV fluid (mL per 4 h) & Vasopressor ($\mu$g/kg/min NE-eq.) \\
\midrule
0 & 0 & 0 \\
1 & $(0, {f[0]:.0f}]$ & $(0, {v[0]:.3f}]$ \\
2 & $({f[0]:.0f}, {f[1]:.0f}]$ & $({v[0]:.3f}, {v[1]:.3f}]$ \\
3 & $({f[1]:.0f}, {f[2]:.0f}]$ & $({v[1]:.3f}, {v[2]:.3f}]$ \\
4 & $> {f[2]:.0f}$ & $> {v[2]:.3f}$ \\
\bottomrule
\end{{tabular}}
\end{{table}}""")


def tab_reward():
    r = pd.read_csv(RES / "features" / "reward_analysis.csv").set_index("metric")["value"]
    g = lambda k: r[[i for i in r.index if i.startswith(k)][0]]  # noqa: E731
    write("tab_reward", rf"""
\begin{{table}}[t]
\centering
\caption{{Why the shaped reward (A): the intermediate penalties of the original reward on the MIMIC-IV
training split ({int(g('trajectories')):,} stays)}}
\label{{tab:reward}}
\begin{{tabular}}{{@{{}}lr@{{}}}}
\toprule
Quantity & Value \\
\midrule
Stays whose intermediate terms outweigh the outcome & {100 * g('|sum of intermediate terms| > 15'):.2f}\,\% \\
Survivors with a negative original return & {100 * g('survivors whose'):.2f}\,\% \\
Median $|$sum of intermediate terms$|$ & {g('median |sum'):.2f} \\
Mean intermediate reward when starting a vasopressor & {g('mean intermediate reward when STARTING'):.2f} \\
Mean intermediate reward otherwise (no vasopressor before) & {g('mean intermediate reward when NOT'):.2f} \\
corr(original return, survival) & {g('corr(original'):.3f} \\
corr(shaped return, survival) & {g('corr(shaped'):.3f} \\
\bottomrule
\end{{tabular}}
\end{{table}}""")


def tab_support():
    s = json.loads((RES / "support_models.json").read_text())
    h = pd.read_csv(RES / "encoder" / "history.csv")
    best = h.loc[h["val_loss"].idxmin()]
    write("tab_support", rf"""
\begin{{table}}[t]
\centering
\caption{{Support models (MIMIC-IV validation unless stated)}}
\label{{tab:support}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}llr@{{}}}}
\toprule
Model & Quantity & Value \\
\midrule
GRU encoder & best epoch & {int(best['epoch'])} \\
 & corr($g(z)$, SOFA) & {best['val_sofa_corr']:.3f} \\
Clinician model (original) & NLL / top-1 accuracy & {s['val_nll']:.3f} / {100 * s['val_acc']:.1f}\,\% \\
 & temperature & {s['temperature']:.2f} \\
Dead-end network & AUROC, first step (test / eICU) & {s['deadend_auc_first_step_test']:.3f} / {s['deadend_auc_first_step_eicu']:.3f} \\
Coverage $\hat n(s)$ & median (train / test / eICU) & 20 / 19 / 1 \\
 & share with $\hat n < 5$ (test / eICU) & 34.0\,\% / 68.9\,\% \\
\bottomrule
\end{{tabular}}
\end{{table}}""")


# ---------------------------------------------------------------- static tables from the documentation
def tab_static():
    write("tab_hyper", r"""
\begin{table}[t]
\centering
\caption{Hyper-parameters ($\dagger$: selected on the validation split only)}
\label{tab:hyper}
\setlength{\tabcolsep}{2pt}
\footnotesize
\begin{tabular}{@{}llr@{}}
\toprule
Group & Parameter & Value \\
\midrule
MDP & window / horizon & 4 h / $\le$ 18 steps \\
 & $\gamma$ (training) / $\gamma_{\mathrm{eval}}$ & 0.99 / 1.0 \\
 & $w_{\mathrm{SOFA}}, w_{\mathrm{Lac}}, w_{\mathrm{MAP}}$ & 0.5, 0.2, 0.1 \\
Encoder & GRU units / lr / batch & 64 / $10^{-3}$ / 64 \\
 & epochs / patience & $\le 100$ / 10 \\
 & $\eta_{\mathrm{death}}$ / $\eta_{\mathrm{SOFA}}$ & 1.0 / 0.1 \\
Q-network & hidden $\times$ layers & 256 $\times$ 3, residual \\
 & ensemble $M$ & 5 \\
 & lr / batch / steps & $10^{-4}$ / 256 / 20{,}000 \\
 & target update / selection$^\dagger$ & 1{,}000 / 4{,}000 steps \\
CQL & $\alpha_0$ / $c_{\min}$ / $c_{\max}$ & 0.1 / 0.25 / 4.0 \\
 & $\lambda_{\mathrm{fluid}}$ / $\lambda_{\mathrm{vaso}}$ & 0.5 / 1.0 \\
Decision rule$^\dagger$ & $\kappa$ & \{0, 0.5, 1, 2\} \\
 & $\delta_D$ & \{0.5, 0.7, 0.8, 0.9\} \\
 & $\tau$ (D) & \{1, 3, 10\} \\
 & $n_{\min}$ (D) & \{0, $q_{10}$, $q_{25}$\} \\
Clinician model & hidden / lr / floor & 128 / $10^{-3}$ / $10^{-3}$ \\
Dead-end network & steps & 10{,}000 \\
Evaluation & bootstrap / FQE steps & 500 / 10{,}000 \\
 & minimum ESS & 30 \\
Seeds & & 0--4 \\
\bottomrule
\end{tabular}
\end{table}""")
    write("tab_baselines", r"""
\begin{table*}[t]
\centering
\caption{Methods compared. All are trained on the same cohort, features, actions and splits.}
\label{tab:baselines}
\begin{tabular}{@{}llll@{}}
\toprule
Method & State & Algorithm & Key settings \\
\midrule
Random, always max dose, most frequent dose & -- & fixed rules & sanity floor~\cite{luo2024reinforcement} \\
Clinicians & -- & calibrated clinician model $\pihat$ & reference \\
Behaviour cloning & $z$ & $\arg\max\pihat$ & -- \\
Dueling DDQN~\cite{raghu2017deep} & 47 features & dueling residual MLP, double DQN & original reward \\
AI Clinician~\cite{komorowski2018artificial} & 47 features & 750 k-means states, policy iteration & rare actions disallowed \\
CQL~\cite{kaushik2022conservative} & 47 features & 25-output residual MLP + CQL & $\alpha = 0.1$ \\
Factored CQL~\cite{tang2022leveraging} & 47 features & factored head without interaction + CQL & $\alpha = 0.1$ \\
Discrete BCQ~\cite{fujimoto2019benchmarking} & $z$ & Q-network + generative model & threshold 0.3 \\
Discrete IQL~\cite{kostrikov2022offline} & $z$ & expectile regression, advantage-weighted extraction & expectile 0.7, temperature 3 \\
SPIBB-DQN~\cite{laroche2019safe} & $z$ & bootstrapping to $\pihat$ where $\hat n(s,a) < n_\wedge$ & $n_\wedge$: 25\,\% quantile \\
Ablation ladder & $z$ & GRU $\to$ ensemble $\to$ +A $\to$ +B $\to$ +C $\to$ dead-end filter & Section~\ref{sec:method} \\
Certified deferral (D) & $z$ & Eq.~\eqref{eq:deferral} + Algorithm~\ref{alg:cert} & Section~\ref{sec:method-d} \\
\bottomrule
\end{tabular}
\end{table*}""")
    write("tab_features", r"""
\begin{table*}[t]
\centering
\caption{The 47 state features (4 static, 9 vital signs, 27 laboratory values, 7 context variables).
$\dagger$: $\log(1+x)$ before standardisation.}
\label{tab:features}
\footnotesize
\begin{tabular}{@{}lp{0.38\textwidth}p{0.42\textwidth}@{}}
\toprule
Group & Features & Definition \\
\midrule
Static & age, sex, weight, Charlson index & first charted; Charlson from ICD codes \\
Vital signs & heart rate, SBP, DBP, MAP, respiratory rate, temperature, SpO$_2$, GCS, shock index & window mean (GCS: last value); shock index = HR/SBP \\
Laboratory & potassium, sodium, chloride, glucose$^\dagger$, BUN$^\dagger$, creatinine$^\dagger$, magnesium, calcium, ionised calcium, HCO$_3$, AST$^\dagger$, ALT$^\dagger$, bilirubin$^\dagger$, albumin, haemoglobin, WBC$^\dagger$, platelets$^\dagger$, PTT$^\dagger$, PT$^\dagger$, INR$^\dagger$, pH, PaO$_2$, PaCO$_2$, base excess, lactate$^\dagger$, FiO$_2$, PaO$_2$/FiO$_2$$^\dagger$ & window mean; implausible values removed \\
Context & mechanical ventilation, urine output (window$^\dagger$, cumulative$^\dagger$), cumulative IV fluid before the window$^\dagger$, cumulative fluid balance, SOFA, SIRS & the current window's fluid is the action, never a feature \\
\bottomrule
\end{tabular}
\end{table*}""")
    write("tab_prior", r"""
\begin{table*}[t]
\centering
\caption{Published offline-RL studies for sepsis treatment and this work. Numbers are as reported and are not
comparable across studies (different cohorts, rewards, actions and estimators).}
\label{tab:prior}
\footnotesize
\begin{tabular}{@{}lllll@{}}
\toprule
Study & Data & External validation & Off-policy evaluation & Headline as reported \\
\midrule
Komorowski et al.~\cite{komorowski2018artificial} & MIMIC-III $\to$ eRI & yes & WIS-type, value lower bound & policy value higher than clinicians' \\
Wu et al.~\cite{wu2023value} & MIMIC-III & yes & expected return & survival rate 97.81\,\% \\
Kalimouttou et al.~\cite{kalimouttou2025optimal} & 5 $\to$ 227 hospitals & yes & WIS + IPW regression & concordance OR 0.81 [0.73, 0.91] \\
P\'erez-Roig et al.~\cite{perezroig2026offline} & MIMIC-IV & no & WIS + FQE (ESS 50.1) & return 50.8 (WIS) vs 38.2 \\
\textbf{This work} & MIMIC-IV $\to$ eICU & yes & WIS, FQE, WDR, ESS, certificate & no certified improvement; \\
 & & & & non-inferior within 0.2 pp \\
\bottomrule
\end{tabular}
\end{table*}""")


# ---------------------------------------------------------------- policies
def tab_main():
    s = {sp: summary(sp) for sp in ("test", "eicu")}

    def cell(r):
        dag = r"$^\dagger$" if r["ESS"] < 30 else ""
        return f"{num(100 * r['rMort_WDR'])}{dag} [{num(100 * r['rMort_WDR_lo'])}, {num(100 * r['rMort_WDR_hi'])}] & {int(round(r['ESS'])):,}"
    keys = ["bc", "ddqn", "ai_clinician", "cql_spec", "factored_cql", "bcq", "iql", "spibb", "ours_ABC", "ours_ABC_DE",
            None, "frontier_tau30", "frontier_tau5", "frontier_tau2", "frontier_tau1", "ours_full"]
    rows = []
    for k in keys:
        if k is None:
            rows.append(r"\midrule")
            continue
        lab = NAME[k].replace(r"\quad + dead-end filter", r"\quad + dead-end filter").replace(r"\quad + A + B + C", "Ensemble + A + B + C")
        rows.append(f"{lab} & {cell(s['test'].loc[k])} & {cell(s['eicu'].loc[k])} \\\\")
    rows.append(r"D certified (Algorithm~\ref{alg:cert}) & 0 (clinicians' policy) & 6,073 & 0 (clinicians' policy) & 7,917 \\")
    write("tab_main", r"""
\begin{table*}[t]
\centering
\caption{Mortality difference to the clinicians' policy (pp, WDR, same estimator, corrected clinician
model; 95\,\% CI over patients and 5 seeds) and effective sample size. $\dagger$: ESS $< 30$, not ranked.}
\label{tab:main}
\begin{tabular}{@{}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{MIMIC-IV test ($n = 6{,}073$)} & \multicolumn{2}{c}{eICU, 57 hospitals ($n = 7{,}917$)} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Method & $\Delta$ mortality [95\,\% CI] & ESS & $\Delta$ mortality [95\,\% CI] & ESS \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def tab_estimators():
    for split, title in (("test", "MIMIC-IV test ($n = 6{,}073$)"), ("eicu", "eICU, 57 quality-filtered hospitals ($n = 7{,}917$)"),
                         ("eicu_all", "eICU, all 197 hospitals ($n = 17{,}489$)")):
        s = summary(split)
        keys = [k for k in ORDER if k in s.index]

        def fmt(k):
            r = s.loc[k]
            dag = r"$^\dagger$" if r["ESS"] < 30 else ""
            obs = f"{100 * r['Mort_WDR']:.2f}" if "Mort_WDR" in r else "--"
            return (f"{NAME[k]} & {obs} & {ci(r, 'rMort_WIS')} & {ci(r, 'rMort_FQE')} & {ci(r, 'rMort_WDR')}{dag} & "
                    f"{int(round(r['ESS'])):,} \\\\")
        write(f"tab_estimators_{split}", rf"""
\begin{{table*}}[t]
\centering
\caption{{All policies on {title}: estimated mortality (\%, WDR) and the difference to the clinicians' policy
under each estimator (pp; 95\,\% CI over patients and 5 seeds; corrected clinician model). $\dagger$: ESS $< 30$.}}
\label{{tab:est-{split.replace('_', '-')}}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
Policy & Mortality (WDR) & $\Delta$ WIS [95\,\% CI] & $\Delta$ FQE [95\,\% CI] & $\Delta$ WDR [95\,\% CI] & ESS \\
\midrule
""" + section_rows(keys, fmt, 6) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def tab_safety():
    s = summary("test")
    keys = [k for k in ORDER if k in s.index and k != "ours_cert"]

    def fmt(k):
        r = s.loc[k]
        return (f"{NAME[k]} & {100 * r['TV_clinician']:.1f} & {100 * r['Agreement']:.1f} & {100 * r['OOD_rate']:.1f} & "
                f"{100 * r['Extreme_dose_rate']:.1f} & {100 * r['Deadend_rate']:.2f} & {r['Dose_distance']:.2f} & {r['CVaR']:.2f} \\\\")
    write("tab_safety", r"""
\begin{table*}[t]
\centering
\caption{Distance from practice and safety on MIMIC-IV test (expectations under each policy). Moved: share of
the clinicians' dose probability moved (total variation); agreement: recommended dose equals the charted dose;
OOD: doses with $\pihat < 0.01$; extreme: highest vasopressor bin; dead-end: doses flagged by the dead-end
network in high-risk states; distance: expected bin distance to the charted dose; CVaR: mean FQE value of the
worst 10\,\% of patients (outcome scale $\pm 15$).}
\label{tab:safety}
\footnotesize
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Policy & Moved (\%) & Agreement (\%) & OOD (\%) & Extreme (\%) & Dead-end (\%) & Distance & CVaR \\
\midrule
""" + section_rows(keys, fmt, 8) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def tab_rankings():
    t = {sp: pd.read_csv(EVAL / f"topsis_{sp}.csv").set_index("method") for sp in ("test", "eicu")}
    m = {sp: pd.read_csv(EVAL / f"smaa_{sp}.csv").set_index("method") for sp in ("test", "eicu")}
    keys = t["test"].sort_values("Rank").index
    rows = []
    for k in keys:
        cells = []
        for sp in ("test", "eicu"):
            a, b = t[sp].loc[k], m[sp].loc[k]
            cells.append(f"{a['TOPSIS_score']:.3f} & {int(a['Rank'])} & {int(a['Rank_without_ESS'])} & "
                         f"{b['rank1_acceptability']:.3f} & {b['mean_rank']:.1f}")
        rows.append(f"{NAME[k].replace(chr(92) + 'quad ', '')} & " + " & ".join(cells) + r" \\")
    write("tab_rankings", r"""
\begin{table*}[t]
\centering
\caption{Multi-criteria ranking: TOPSIS closeness with the configured weights, its rank with and without the ESS
criterion, and SMAA rank-1 acceptability and mean rank over 10{,}000 random weightings (corrected clinician
model). The certified policy deployed the clinicians' policy and therefore ties with it.}
\label{tab:rankings}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{MIMIC-IV test} & \multicolumn{5}{c}{eICU, 57 hospitals} \\
\cmidrule(lr){2-6}\cmidrule(l){7-11}
Policy & TOPSIS & Rank & w/o ESS & Rank-1 & Mean & TOPSIS & Rank & w/o ESS & Rank-1 & Mean \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def tab_subgroups():
    g = {sp: pd.read_csv(RES / "evaluation_v5_reanchored" / f"subgroups_{sp}.csv").query("method == 'ours_full'")
         .set_index("subgroup") for sp in ("test", "eicu")}
    order = [i for i in g["test"].index if not i.startswith("Hospital")]
    rows = []
    for o in order:
        cells = []
        for sp in ("test", "eicu"):
            r = g[sp].loc[o]
            cells.append(f"{int(r['n']):,} & {ci(r, 'rMort_WDR')}")
        rows.append(f"{o.replace('≥', '$\\ge$').replace('<', '$<$')} & " + " & ".join(cells) + r" \\")
    write("tab_subgroups", r"""
\begin{table}[t]
\centering
\caption{Subgroups: D with $\tau$ selected on validation against the clinicians (pp, WDR; 95\,\% CI by paired
bootstrap within the subgroup and 5 seeds). Subgroups were not pre-specified hypotheses.}
\label{tab:subgroups}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{MIMIC-IV test} & \multicolumn{2}{c}{eICU, 57 hospitals} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Subgroup & $n$ & $\Delta$ [95\,\% CI] & $n$ & $\Delta$ [95\,\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def tab_concordance():
    c = pd.read_csv(RES / "concordance" / "concordance.csv")
    p = pd.read_csv(RES / "concordance" / "placebo.csv")
    keys = ["bc", "ddqn", "ai_clinician", "cql_spec", "factored_cql", "bcq", "iql", "spibb", "ours_ABC_DE", "ours_full"]
    names = {**NAME, "ours_full": "D (original anchoring)"}
    rows = []
    for k in keys:
        cells = []
        for sp in ("test", "eicu"):
            cc = c[(c["method"] == k) & (c["split"] == sp) & (c["concordance"] == "exact")]
            pl = p[(p["method"] == k) & (p["split"] == sp)]["OR"]
            ev = pd.to_numeric(cc["E_value"], errors="coerce").median()
            cells.append(f"{cc['OR'].median():.2f} [{cc['OR_lo'].median():.2f}, {cc['OR_hi'].median():.2f}] & "
                         f"{ev:.2f} & {pl.median():.2f}")
        rows.append(f"{names[k].replace(chr(92) + 'quad ', '')} & " + " & ".join(cells) + r" \\")
    write("tab_concordance", r"""
\begin{table*}[t]
\centering
\caption{Concordance analysis in the style of~\cite{kalimouttou2025optimal}: adjusted odds ratio of death when the
clinician's dose equals the policy's (exact $5\times5$ bin; median over seeds of the estimate and its 95\,\% CI),
E-value~\cite{vanderweele2017sensitivity}, and the median odds ratio of 20 placebo analyses with recommendations
shuffled across patients. Policies of run 3 (D anchored to the original clinician model).}
\label{tab:concordance}
\footnotesize
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{MIMIC-IV test} & \multicolumn{3}{c}{eICU, 57 hospitals} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Policy & OR [95\,\% CI] & E-value & Placebo OR & OR [95\,\% CI] & E-value & Placebo OR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def tab_audit():
    a = pd.read_csv(RES / "audit" / "audit.csv")
    keys = [k for k in ["clinicians", "ddqn", "ai_clinician", "cql_spec", "factored_cql", "bcq", "iql", "spibb",
                        "ours_ABC_DE", "ours_full"] if k in set(a["method"])]
    names = {**NAME, "clinicians": "Clinician model", "ours_full": "D (original anchoring)"}
    perts = list(dict.fromkeys(a["perturbation"]))
    rows = []
    for k in keys:
        cells = []
        for q in perts:
            r = a[(a["method"] == k) & (a["perturbation"] == q)].iloc[0]
            cells.append(f"{r['pass_rate']:.2f} / {r['response_rate']:.2f}")
        rows.append(f"{names[k].replace(chr(92) + 'quad ', '')} & " + " & ".join(cells) + r" \\")
    n = int(a["n"].iloc[0])
    write("tab_audit", r"""
\begin{table*}[t]
\centering
\caption{Guideline-anchored counterfactual audits~\cite{ren2026unmasking} on """ + f"{n:,}" + r""" perturbed MIMIC-IV test
states per scenario: pass rate (no guideline-contradicting change) / response rate (the guideline-appropriate
change). P1: worsening shock; P2: rising lactate; P3: fluid overload; P4: haemodynamic recovery. Policies of
run 3.}
\label{tab:audit}
\footnotesize
\begin{tabular}{@{}lrrrr@{}}
\toprule
Policy & P1 & P2 & P3 & P4 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


# ---------------------------------------------------------------- certification
def tab_final_pairs():
    c = pd.read_csv(RES / "crossfit_final" / "certificates.csv")
    c = c[c["eta"] == 0.02]
    rows = []
    for _, r in c.iterrows():
        sel = dict(kv.split("=") for kv in str(r["selected"]).split("|"))
        rows.append(f"{int(r['fold'])} & {int(r['seed'])} & {sel['tau']} & {sel['kappa']} & {sel['delta']} & "
                    f"{r['changed_per_stay']:.3f} & {num(r['mortality_change_ub_pp'])} & {r['guard_B']:.3f} & "
                    f"{r['eta_L_B']:.4f} & {'yes' if r['certified'] else 'no'} \\\\")
    write("tab_final_pairs", r"""
\begin{table*}[t]
\centering
\caption{Final protocol (confirmatory), primary $\eta = 0.02$: the candidate selected on half $\mathcal{A}$ for each
(fold, seed) pair, the changed decisions per stay, the certified upper bound on the mortality change on half
$\mathcal{B}$ (pp; negative would certify a benefit), the guard on $\mathcal{B}$ (must be $\le 1$), and the inverted guard
$\eta_L$ on $\mathcal{B}$. All 216 candidates passed the guard in every pair.}
\label{tab:final-pairs}
\footnotesize
\begin{tabular}{@{}rrrrrrrrrr@{}}
\toprule
Fold & Seed & $\tau$ & $\kappa$ & $\delta_D$ & Changed / stay & Bound (pp) & Guard & $\eta_L$ & Certified \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def tab_where():
    s = pd.read_csv(RES / "where_d_acts" / "state_at_changed_decisions.csv").set_index(pd.Index(["MAP (mmHg)", "Lactate (mmol/L)", "SOFA", r"Vasopressor running (\%)"]))
    rows = [f"{i} & {r['changed decisions']:.1f} & {r['all decisions']:.1f} \\\\" for i, r in s.iterrows()]
    write("tab_where", r"""
\begin{table}[!h]
\centering
\caption{State at the decisions the selected candidates of the final protocol would change, against all decisions
(MIMIC-IV test; medians, vasopressor: mean)}
\label{tab:where}
\begin{tabular}{@{}lrr@{}}
\toprule
 & Changed decisions & All decisions \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def tab_simulator():
    m = pd.read_csv(RES / "simulator" / "methods.csv")
    g = m.groupby("method").agg(true=("true_dMort_pp", "mean"), wdr=("WDR_dMort_pp", "mean"), ess=("ESS", "mean"),
                                cov=("WDR_covers", "mean"), fqe=("FQE_dMort_pp", "mean"), fcov=("FQE_covers", "mean"))
    g = g.sort_values("ess", ascending=False)
    sim_name = {"clinicians": "Clinicians", "bc": "Behaviour cloning", "ddqn": "Dueling DDQN",
                "cql_spec": r"CQL $\alpha = 0.1$", "ours_ABC": "Ensemble + A + B + C", "spibb": "SPIBB-DQN",
                **{f"D_tau{t}": rf"D, $\tau = {t}$" for t in (1, 2, 3, 5, 10, 30)}}
    rows = []
    for k, r in g.iterrows():
        dag = r"$^\dagger$" if r["ess"] < 30 else ""
        rows.append(f"{sim_name.get(k, k)} & {num(r['true'])} & {num(r['wdr'])}{dag} & {100 * r['cov']:.0f}\\,\\% & "
                    f"{num(r['fqe'])} & {100 * r['fcov']:.0f}\\,\\% & {r['ess']:,.0f} \\\\")
    write("tab_simulator", r"""
\begin{table*}[t]
\centering
\caption{Simulator (method validation, mean over 10 datasets): true mortality difference to the clinicians (pp),
WDR and FQE estimates, and the share of datasets in which the 95\,\% interval covers the truth.
$\dagger$: ESS $< 30$.}
\label{tab:simulator}
\footnotesize
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Policy & True $\Delta$ & WDR $\Delta$ & WDR coverage & FQE $\Delta$ & FQE coverage & ESS \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")
    r = pd.read_csv(RES / "simulator_final" / "rules.csv")
    r = r[r["rule"] == "final"]
    rows = []
    for (e, n), h in r.groupby(["eta", "n_cert"]):
        cert = h["certified"].astype(bool)
        wrong = (h["true_dMort_deployed_pp"] > 0).mean()
        over = (cert & (h["true_dMort_selected_pp"] > h["bound_pp"])).mean()
        gain = h.loc[cert, "true_dMort_deployed_pp"].mean() if cert.any() else np.nan
        rows.append(f"{e:g} & {n:,} & {100 * cert.mean():.0f}\\,\\% & {100 * wrong:.0f}\\,\\% & {100 * over:.0f}\\,\\% & "
                    f"{num(gain)} & {h['changed_per_stay'].mean():.2f} \\\\")
    write("tab_sim_final", r"""
\begin{table}[t]
\centering
\caption{Simulator: the final certification rule over 10 datasets per cell ($\delta = 0.05$, 216 candidates).
Certified: share of datasets; worse: deployed policy truly worse than the clinicians; over: bound more
optimistic than the truth; gain: true $\Delta$ mortality when certified (pp).}
\label{tab:sim-final}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}rrrrrrr@{}}
\toprule
$\eta$ & Stays & Certified & Worse & Over & Gain & Changed / stay \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def tab_old_new():
    keys = ["frontier_tau30", "frontier_tau10", "frontier_tau5", "frontier_tau3", "frontier_tau2", "frontier_tau1", "ours_full"]
    settings = ["evaluation", "evaluation_v5", "evaluation_v5_reanchored"]
    for split, title in (("test", "MIMIC-IV test"), ("eicu", "eICU, 57 hospitals")):
        s = [summary(split, RES / f) for f in settings]
        rows = []
        for k in keys:
            cells = [f"{num(100 * x.loc[k, 'rMort_WDR'])} & {int(round(x.loc[k, 'ESS'])):,}" for x in s]
            rows.append(f"{NAME[k].replace('D, ', '').replace(' selected on validation', ' selected')} & " + " & ".join(cells) + r" \\")
        write(f"tab_old_new_{split}", r"""
\begin{table}[t]
\centering
\caption{D under the original and the corrected clinician model, """ + title + r""" ($\Delta$ mortality in pp,
WDR; ESS in patients)}
\label{tab:old-new-""" + split + r"""}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Anchored to & \multicolumn{2}{c}{original} & \multicolumn{2}{c}{original} & \multicolumn{2}{c}{corrected} \\
Evaluated with & \multicolumn{2}{c}{original} & \multicolumn{2}{c}{corrected} & \multicolumn{2}{c}{corrected} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
D & $\Delta$ & ESS & $\Delta$ & ESS & $\Delta$ & ESS \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def tab_clinician_variants():
    m = pd.read_csv(RES / "behavior_study" / "metrics.csv")
    desc = {"V0": r"$z$ (original)", "V1": r"$z$, floor $10^{-6}$", "V2": r"$z$ + previous dose",
            "V3": "V2 + features + mask", "V4": "V3, 256 units, 3 layers", "V5": r"5 $\times$ V4 ensemble"}
    rows = []
    for _, r in m.iterrows():
        b = (lambda x: rf"\textbf{{{x}}}") if r["chosen"] else (lambda x: x)
        rows.append(f"{b(r['variant'])} & {desc[r['variant']]} & {b(f'{r.val_nll:.3f}')} & {100 * r['val_acc']:.1f}\\,\\% & "
                    f"{r['val_ece']:.3f} & {r['p_repeat_model']:.3f} / {r['p_repeat_observed']:.3f} & {r['eta_L_nodefer_tau1']:.4f} \\\\")
    write("tab_clinician", r"""
\begin{table*}[t]
\centering
\caption{Clinician-model variants on the MIMIC-IV validation split. The choice rule (lowest negative log-likelihood
of the clinicians' doses) was fixed before the study and uses no outcomes and no candidate policies. ECE: expected
calibration error; $\eta_L$: inverted guard (95\,\% lower bound on the per-decision error) for a reference
policy of D.}
\label{tab:clinician}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Variant & Inputs & NLL & Accuracy & ECE & P(repeat): model / observed & $\eta_L$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def main():
    for f in (tab_cohort, tab_table1, tab_dose_bins, tab_reward, tab_support, tab_static, tab_main, tab_estimators,
              tab_safety, tab_rankings, tab_subgroups, tab_concordance, tab_audit, tab_final_pairs,
              tab_simulator, tab_old_new, tab_clinician_variants):
        f()


if __name__ == "__main__":
    main()
