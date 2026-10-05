"""
Safety metrics (blueprint Sect. 10.2), clinician discordance (Sect. 10.3)
and TOPSIS multi-criteria ranking.
"""

import numpy as np
import pandas as pd

from ..models.networks import N_BINS


def safety_metrics(pi_e, actions, pi_b, q_dead, d, V0, cfg, delta):
    """
    All rates are EXPECTATIONS under the evaluation policy π_e (so a stochastic policy cannot
    hide unsafe probability mass behind a safe mode):
      CVaR_q           mean FQE value of the worst q fraction of patients
      OOD_rate         E_s Σ_a π_e(a|s) 1[π̂_b(a|s) < 0.01]
      Extreme_dose     E_s Σ_a π_e(a|s) 1[vasopressor bin = 4]
      Deadend_rate     in high-risk states (top 20 % of clinician-action risk −Q_D),
                       E Σ_a π_e(a|s) 1[Q_D(s,a) ≤ −δ]
      Dose_distance    E_s Σ_a π_e(a|s) (|f − f_clin| + |v − v_clin|)  (closeness to practice)
      TV_clinician     E_s ½ Σ_a |π_e(a|s) − π̂_b(a|s)|: share of the clinicians' dosing
                       probability the policy moves elsewhere (x-axis of the D frontier)
    """
    e = cfg["evaluation"]
    valid = d["valid"] > 0
    P = pi_e[valid]
    a_grid = np.arange(P.shape[-1])
    f_grid, v_grid = a_grid % N_BINS, a_grid // N_BINS

    k = max(1, int(np.ceil(e["cvar_q"] * len(V0))))
    cvar = float(np.sort(V0)[:k].mean())

    ood = (P * (pi_b[valid] < e["ood_threshold"])).sum(-1).mean()
    extreme = (P * (v_grid == N_BINS - 1)).sum(-1).mean()

    qd = q_dead[valid]
    risk = -np.take_along_axis(q_dead, d["a"][..., None], -1)[..., 0][valid]
    high = risk >= np.quantile(risk, e["highrisk_quantile"])
    dead = (P[high] * (qd[high] <= -delta)).sum(-1).mean() if high.any() else 0.0

    f_c, v_c = d["f"][valid], d["v"][valid]
    dist = (np.abs(f_grid[None] - f_c[:, None]) + np.abs(v_grid[None] - v_c[:, None]))
    return {
        "CVaR": cvar,
        "OOD_rate": float(ood),
        "Extreme_dose_rate": float(extreme),
        "Deadend_rate": float(dead),
        "Dose_distance": float((P * dist).sum(-1).mean()),
        "TV_clinician": float(0.5 * np.abs(P - pi_b[valid]).sum(-1).mean()),
        "Agreement": float((actions[valid] == d["a"][valid]).mean()),
    }


def discordance(actions, d):
    """
    Severity-adjusted discordance (Eq. 21):
      logit Pr(death) = β0 + β1 δ̄ + β' x,  x = baseline SOFA, lactate, age, Charlson, ventilation
    δ_t = |f_human − f_AI| + |v_human − v_AI|, δ̄ = patient mean.
    """
    import statsmodels.api as sm

    valid = d["valid"] > 0
    dev = (np.abs(d["f"] - actions % N_BINS) + np.abs(d["v"] - actions // N_BINS)) * valid
    dbar = dev.sum(1) / valid.sum(1)
    X = pd.DataFrame(d["baseline"], columns=["sofa", "lactate", "age", "charlson", "vent"])
    X.insert(0, "deviation", dbar)
    X = sm.add_constant(X)
    try:
        fit = sm.Logit(d["died"], X).fit(disp=0, maxiter=200)
        ci = fit.conf_int().loc["deviation"]
        out = {"beta1": float(fit.params["deviation"]), "beta1_lo": float(ci[0]),
               "beta1_hi": float(ci[1]), "p_value": float(fit.pvalues["deviation"])}
        grid = np.linspace(0, np.quantile(dbar, 0.99), 25)
        base = X.mean().to_frame().T
        curve = pd.concat([base.assign(deviation=g) for g in grid])
        out["curve"] = pd.DataFrame({"deviation": grid, "mortality": fit.predict(curve).values})
    except Exception as exc:                       # perfect separation on tiny data, etc.
        out = {"beta1": np.nan, "beta1_lo": np.nan, "beta1_hi": np.nan, "p_value": np.nan,
               "error": str(exc)}
    out["mean_deviation"] = float(dbar.mean())
    return out


def topsis(table, criteria):
    """
    TOPSIS (Hwang & Yoon 1981).
    table: DataFrame (methods x metrics); criteria: {metric: [weight, +1 benefit / −1 cost]}
    Returns DataFrame with closeness coefficient and rank.
    """
    cols = [c for c in criteria if c in table.columns]
    M = table[cols].astype(float)
    M = M.fillna(M.mean())
    w = np.array([criteria[c][0] for c in cols], float)
    w = w / w.sum()
    sign = np.array([criteria[c][1] for c in cols])
    norm = M / np.sqrt((M ** 2).sum(0)).replace(0, 1)
    V = norm * w
    ideal = np.where(sign > 0, V.max(0), V.min(0))
    anti = np.where(sign > 0, V.min(0), V.max(0))
    d_plus = np.sqrt(((V - ideal) ** 2).sum(1))
    d_minus = np.sqrt(((V - anti) ** 2).sum(1))
    score = d_minus / (d_plus + d_minus).replace(0, np.nan)
    out = table[cols].copy()
    out["TOPSIS_score"] = score
    out["Rank"] = score.rank(ascending=False, method="min").astype(int)
    return out.sort_values("Rank")


def smaa(table, criteria, n=10000, seed=0):
    """
    SMAA-style robustness of the TOPSIS ranking: weights drawn uniformly from the simplex
    (Dirichlet(1)); returns each method's rank-1 acceptability and mean rank.
    """
    rng = np.random.default_rng(seed)
    cols = [c for c in criteria if c in table.columns]
    W = rng.dirichlet(np.ones(len(cols)), size=n)
    ranks = np.zeros((n, len(table)))
    for i, w in enumerate(W):
        crit = {c: [w[j], criteria[c][1]] for j, c in enumerate(cols)}
        r = topsis(table, crit)["Rank"].reindex(table.index)
        ranks[i] = r.values
    return pd.DataFrame({"rank1_acceptability": (ranks == 1).mean(0),
                         "mean_rank": ranks.mean(0)}, index=table.index).sort_values("mean_rank")
