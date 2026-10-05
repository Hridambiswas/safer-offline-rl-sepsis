"""
Build 4-hour MDP steps from the intermediate tables (blueprint Sect. 3, 4.1).

For each ICU stay with suspected infection at t0 (hours from ICU admission):
  step k covers [t0 - 24 + 4k, t0 - 20 + 4k), k = 0..17   (t0 - 24 h ... t0 + 48 h)
  steps outside the ICU stay are dropped.
Sepsis-3: SOFA >= 2 in some step overlapping [t0 - 24 h, t0 + 24 h]
(baseline SOFA assumed 0, as in the MIT-LCP mimic-code sepsis3 concept).

Output: one row per (stay, step) with
  raw feature values (forward-filled within the stay, still with NaN where never measured),
  m_<var>   1 if measured in this window,
  tau_<var> hours since last measurement (capped),
  fluid_ml  total IV fluid given during the window,
  vaso      max norepinephrine-equivalent rate during the window (mcg/kg/min),
  died, stay_id, patient_id, step.
"""

import numpy as np
import pandas as pd

from .common import (
    FEATURES, MAX_FLUID_ML, MAX_VASO_NE, MEASURED, sirs_score, sofa_score,
)

TAU_CAP = 72.0


def _window_index(t, t0, before, width, n_steps):
    k = np.floor((t - (t0 - before)) / width)
    return np.where((k >= 0) & (k < n_steps), k, np.nan)


def build_windows(d, cfg):
    c = cfg["cohort"]
    W = c["window_hours"]
    before, after = c["hours_before_onset"], c["hours_after_onset"]
    n_steps = (before + after) // W

    st = d["stays"].copy()
    st = st[(st["age"] >= c["min_age"]) & st["t_susp"].notna()
            & (st["t_susp"] >= -before) & (st["t_susp"] <= st["los_h"])]
    t0 = st.set_index("stay_id")["t_susp"]
    los = st.set_index("stay_id")["los_h"]

    # --------------------------------------------------------
    # Step grid
    # --------------------------------------------------------
    grid = pd.DataFrame(
        [(s, k) for s in t0.index for k in range(n_steps)], columns=["stay_id", "step"])
    grid["start"] = grid["stay_id"].map(t0) - before + W * grid["step"]
    grid["end"] = grid["start"] + W
    grid = grid[(grid["end"] > 0) & (grid["start"] < grid["stay_id"].map(los))]

    # --------------------------------------------------------
    # Observations -> window means (GCS: last value, urine: sum)
    # --------------------------------------------------------
    ev = d["events"]
    ev = ev[ev["stay_id"].isin(t0.index)].copy()
    ev["step"] = _window_index(ev["t"].values, ev["stay_id"].map(t0).values, before, W, n_steps)
    ev = ev.dropna(subset=["step"])
    ev["step"] = ev["step"].astype(int)

    obs = ev[~ev["var"].isin(["gcs", "urine"])].groupby(["stay_id", "step", "var"])["value"].mean()
    gcs = ev[ev["var"] == "gcs"].sort_values("t").groupby(["stay_id", "step"])["value"].last()
    urine = ev[ev["var"] == "urine"].groupby(["stay_id", "step"])["value"].sum()

    obs = obs.unstack("var")
    obs["gcs"] = gcs
    df = grid.merge(obs.reset_index(), on=["stay_id", "step"], how="left")
    df = df.merge(urine.rename("urine_4h").reset_index(), on=["stay_id", "step"], how="left")

    for v in MEASURED + ["urine_4h"]:
        if v not in df:
            df[v] = np.nan

    # --------------------------------------------------------
    # Actions: fluid (prorated volume) and vasopressor (max rate)
    # --------------------------------------------------------
    fl = d["fluids"]
    fl = fl[fl["stay_id"].isin(t0.index) & (fl["amount_ml"] <= MAX_FLUID_ML)]
    va = d["vaso"]
    va = va[va["stay_id"].isin(t0.index) & (va["rate"] <= MAX_VASO_NE)]

    df["fluid_ml"] = _prorate(df, fl)
    df["vaso"] = _max_overlap(df, va, "rate")

    # doses in the PRECEDING 4 hours: part of the patient's history (encoder input) and
    # the only vasopressor information allowed in the state (no current-action leakage)
    prev = df[["stay_id", "start", "end"]].assign(start=df["start"] - W, end=df["end"] - W)
    df["fluid_prev"] = _prorate(prev, fl)
    df["vaso_prev"] = _max_overlap(prev, va, "rate")
    df["mechvent"] = (_max_overlap(df, d["vent"].assign(one=1.0), "one") > 0).astype(float)

    # --------------------------------------------------------
    # Masks and time since last measurement (before forward fill)
    # --------------------------------------------------------
    df = df.sort_values(["stay_id", "step"]).reset_index(drop=True)
    extra = {}
    for v in MEASURED:
        extra[f"m_{v}"] = df[v].notna().astype(float)
        last = df["end"].where(df[v].notna()).groupby(df["stay_id"]).ffill()
        extra[f"tau_{v}"] = (df["end"] - last).fillna(TAU_CAP).clip(upper=TAU_CAP)
    df = pd.concat([df, pd.DataFrame(extra)], axis=1)

    # --------------------------------------------------------
    # Forward fill within the stay (values carry until re-measured)
    # --------------------------------------------------------
    df[MEASURED] = df.groupby("stay_id")[MEASURED].ffill()

    # --------------------------------------------------------
    # Static features
    # --------------------------------------------------------
    stat = st.set_index("stay_id")
    static = ["age", "gender", "weight", "charlson", "died", "patient_id",
              "hospital_id", "race", "chf", "renal"]
    df = pd.concat([df, pd.DataFrame({v: df["stay_id"].map(stat[v]) for v in static})], axis=1)

    # --------------------------------------------------------
    # Derived features
    # --------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        df["shock_index"] = df["hr"] / df["sbp"].where(df["sbp"] > 0)
        fio2 = df["fio2"].where(df["fio2"].notna(), np.where(df["mechvent"] > 0, np.nan, 0.21))
        df["pf_ratio"] = df["pao2"] / fio2

    urine_charted = df["urine_4h"].copy()              # NaN where no urine was charted
    df["urine_4h"] = df["urine_4h"].fillna(0.0)
    g = df.groupby("stay_id")
    df["urine_cum"] = g["urine_4h"].cumsum()
    # fluid given BEFORE this window (the current window's fluid is the action)
    df["fluid_in_cum"] = g["fluid_ml"].cumsum() - df["fluid_ml"]
    df["fluid_balance_cum"] = df["fluid_in_cum"] - (df["urine_cum"] - df["urine_4h"])

    # renal SOFA uses urine output only where it was charted (else creatinine alone, as in
    # mimic-code): an undocumented window must not score as anuria (37.8 % of eICU stays
    # never chart urine). Charted windows of the last 24 h are scaled to a 24-h volume.
    # (reindex: the grouped result is in stay order and sofa_score works positionally)
    urine_24h = (urine_charted.groupby(df["stay_id"]).rolling(6, min_periods=1).mean()
                 .reset_index(level=0, drop=True).reindex(df.index) * (24 / W))
    # cardiovascular SOFA uses the vasopressor dose of the PREVIOUS window: using the current
    # window would leak the clinician's action a_t into the state s_t
    df["sofa"] = sofa_score(df["pf_ratio"], df["mechvent"], df["platelets"], df["bilirubin"],
                            df["map"], df["vaso_prev"], df["gcs"], df["creatinine"], urine_24h)
    df["sirs"] = sirs_score(df["temp"], df["hr"], df["rr"], df["paco2"], df["wbc"])

    # --------------------------------------------------------
    # Sepsis-3 and minimum length
    # --------------------------------------------------------
    near_onset = df["step"] < (before + 24) // W
    sofa_max = df[near_onset].groupby("stay_id")["sofa"].max()
    septic = sofa_max[sofa_max >= c["sofa_increase"]].index
    df = df[df["stay_id"].isin(septic)]

    n = df.groupby("stay_id")["step"].transform("size")
    df = df[n >= c["min_steps"]]

    # first qualifying ICU stay per patient
    first_stay = (df.sort_values(["patient_id", "start"]).groupby("patient_id")["stay_id"].first())
    df = df[df["stay_id"].isin(first_stay.values)]

    # renumber steps 0..T-1 within each trajectory
    df = df.sort_values(["stay_id", "step"]).reset_index(drop=True)
    df["t"] = df.groupby("stay_id").cumcount()

    cols = (["stay_id", "patient_id", "t", "step", "died", "fluid_ml", "vaso",
             "fluid_prev", "vaso_prev", "hospital_id", "race", "chf", "renal"] + FEATURES
            + [f"m_{v}" for v in MEASURED] + [f"tau_{v}" for v in MEASURED])
    return df[cols]


def _overlap(df, intervals):
    """Pairs (window row, interval row) that overlap, with overlap hours."""
    m = df[["stay_id", "start", "end"]].reset_index().merge(
        intervals, on="stay_id", suffixes=("", "_iv"))
    lo = np.maximum(m["start"], m["start_iv"])
    hi = np.minimum(m["end"], m["end_iv"])
    point = (m["end_iv"] <= m["start_iv"]) & (m["start_iv"] >= m["start"]) & (m["start_iv"] < m["end"])
    m["hours"] = (hi - lo).clip(lower=0)
    return m[(m["hours"] > 0) | point], point


def _prorate(df, fluids):
    iv = fluids.rename(columns={"start": "start_iv", "end": "end_iv"})
    m, point = _overlap(df, iv)
    dur = (m["end_iv"] - m["start_iv"])
    share = np.where(dur > 0, m["hours"] / dur.where(dur > 0, 1), 1.0)
    share = np.where(point.loc[m.index], 1.0, share)
    total = (m["amount_ml"] * share).groupby(m["index"]).sum()
    return df.index.map(total).fillna(0.0).values


def _max_overlap(df, intervals, col):
    iv = intervals.rename(columns={"start": "start_iv", "end": "end_iv"})
    m, _ = _overlap(df, iv)
    mx = m.groupby("index")[col].max()
    return df.index.map(mx).fillna(0.0).values
