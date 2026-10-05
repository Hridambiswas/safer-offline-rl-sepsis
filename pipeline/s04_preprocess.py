"""
Step 04 — Feature engineering and MDP tensors (blueprint Sect. 4.1, 5).

- patient-level 70/10/20 split of MIMIC-IV (train / val / test)
- eICU-CRD external validation, two versions:
    eicu      hospitals that document dosing (primary; quality filter in configs)
    eicu_all  every hospital (sensitivity analysis)
- KNN imputation, log(1+x) and z-scoring fitted on MIMIC training rows only
- dose bins: quartiles of non-zero training doses -> 25 actions (a = 5 v + f);
  the same bins encode the preceding window's doses (encoder history)
- rewards: terminal-only, original (Eq. 1), potential-shaped (Eq. 5)

Outputs
  data/processed/<dataset>/{train,val,test,eicu,eicu_all}.npz, meta_<split>.csv, meta.json,
                           preprocessor.pkl
  results/<dataset>/features/{bin_edges,action_counts,reward_analysis,eicu_hospital_quality}.csv
  figures/<dataset>/features/{action_heatmap,reward_terms}.png
"""

import json
import pickle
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
from rlsepsis.data.common import FEATURES  # noqa: E402
from rlsepsis.data.preprocess import (  # noqa: E402
    Preprocessor, fit_bins, split_patients, to_bins, to_tensors,
)

RACE_GROUPS = [("white|caucasian", "White"), ("black|african", "Black"),
               ("hispanic|latino", "Hispanic"), ("asian", "Asian")]


def race_group(s):
    s = str(s).lower()
    for pat, label in RACE_GROUPS:
        if any(p in s for p in pat.split("|")):
            return label
    return "Other/Unknown"


def trajectory_meta(d):
    """One row per stay: subgroup attributes measured at or before sepsis onset."""
    onset = d["step"] <= 6                          # step 6 = t0 (suspected infection)
    base = d[onset] if onset.any() else d
    g = d.sort_values("t").groupby("stay_id")
    gb = base.groupby("stay_id")
    meta = pd.DataFrame({
        "patient_id": g["patient_id"].first(),
        "hospital_id": g["hospital_id"].first(),
        "gender": g["gender"].first(),
        "age": g["age"].first(),
        "race": g["race"].first().map(race_group),
        "chf": g["chf"].first(),
        "renal": g["renal"].first(),
        "sofa0": g["sofa"].first(),
        "lactate0": g["lactate"].first(),
        "shock_at_onset": (((base["vaso"] > 0) | (base["vaso_prev"] > 0))
                           .groupby(base["stay_id"]).any()
                           & (gb["lactate"].max() > 2)).reindex(g.size().index, fill_value=False),
        "died": g["died"].first(),
        "length": g.size(),
    })
    return meta.reset_index()


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    interim = path(cfg, "interim", ds)
    out = path(cfg, "processed", ds)
    res = path(cfg, "results", ds, "features")
    fig = path(cfg, "figures", ds, "features")
    c = cfg["cohort"]
    max_T = (c["hours_before_onset"] + c["hours_after_onset"]) // c["window_hours"]

    mimic = pd.read_pickle(interim / "mimic_windows.pkl")
    eicu = pd.read_pickle(interim / "eicu_windows.pkl")

    # --------------------------------------------------------
    # eICU hospital quality filter (external validation must test practice,
    # not charting habits): hospitals that document IV fluids for most sepsis stays
    # --------------------------------------------------------
    q = cfg["eicu_quality"]
    per_stay = eicu.groupby("stay_id").agg(hospital_id=("hospital_id", "first"),
                                           fluid_doc=("fluid_ml", lambda x: (x > 0).any()),
                                           vaso_doc=("vaso", lambda x: (x > 0).any()))
    hosp = per_stay.groupby("hospital_id").agg(stays=("fluid_doc", "size"),
                                               fluid_documented=("fluid_doc", "mean"),
                                               vasopressor_any=("vaso_doc", "mean"))
    hosp["kept"] = (hosp["stays"] >= q["min_stays"]) & \
                   (hosp["fluid_documented"] >= q["min_fluid_documented"])
    hosp.to_csv(res / "eicu_hospital_quality.csv")
    kept = set(hosp.index[hosp["kept"]])
    mimic_fluid_doc = mimic.groupby("stay_id")["fluid_ml"].apply(lambda x: (x > 0).any()).mean()
    print(f"  eICU hospitals: {len(hosp)} total, {len(kept)} pass the quality filter "
          f"(≥{q['min_stays']} stays, ≥{q['min_fluid_documented']:.0%} with IV fluid charted); "
          f"MIMIC-IV reference: {mimic_fluid_doc:.0%} of stays have IV fluid charted")

    # --------------------------------------------------------
    # Splits
    # --------------------------------------------------------
    mimic["split"] = split_patients(mimic, cfg, seed=0)
    parts = {s: mimic[mimic["split"] == s].copy() for s in ["train", "val", "test"]}
    parts["eicu"] = eicu[eicu["hospital_id"].isin(kept)].copy()
    parts["eicu_all"] = eicu.copy()
    for s, d in parts.items():
        print(f"  {s:<9} stays {d['stay_id'].nunique():>6,}  steps {len(d):>8,}  "
              f"mortality {d.groupby('stay_id')['died'].first().mean():.3f}")

    # --------------------------------------------------------
    # Imputation + scaling fitted on training rows
    # --------------------------------------------------------
    print("  fitting KNN imputer and scaler on training rows ...", flush=True)
    pre = Preprocessor().fit(parts["train"])

    # --------------------------------------------------------
    # Dose bins from non-zero training doses (actions and previous doses)
    # --------------------------------------------------------
    edges = fit_bins(parts["train"], cfg["actions"]["n_bins"])
    pd.DataFrame({"fluid_ml_edges": edges["fluid_ml"],
                  "vaso_ne_mcg_kg_min_edges": edges["vaso"]},
                 index=[f"bin {i}|{i + 1}" for i in range(1, len(edges["vaso"]) + 1)]
                 ).to_csv(res / "bin_edges.csv")
    for d in parts.values():
        d["f"] = to_bins(d["fluid_ml"], edges["fluid_ml"])
        d["v"] = to_bins(d["vaso"], edges["vaso"])
        d["f_prev"] = to_bins(d["fluid_prev"], edges["fluid_ml"])
        d["v_prev"] = to_bins(d["vaso_prev"], edges["vaso"])

    # --------------------------------------------------------
    # Tensors + per-trajectory metadata
    # --------------------------------------------------------
    meta = {"features": FEATURES, "max_T": max_T,
            "bin_edges": {k: list(map(float, v)) for k, v in edges.items()},
            "eicu_hospitals": {"total": int(len(hosp)), "kept": int(len(kept))},
            "counts": {}}
    tensors = {}
    for s, d in parts.items():
        d = d.sort_values(["stay_id", "t"]).reset_index(drop=True)
        imputed = pre.impute(d)
        scaled = pre.scale(imputed)
        tensors[s] = to_tensors(d, scaled, imputed, cfg, max_T)
        bad = {k: [f for j, f in enumerate(FEATURES) if not np.isfinite(v[..., j]).all()]
               if v.ndim == 3 and v.shape[-1] == len(FEATURES) else int((~np.isfinite(v)).sum())
               for k, v in tensors[s].items()
               if v.dtype.kind == "f" and not np.isfinite(v).all()}
        if bad:
            raise ValueError(f"non-finite values in {s} tensors: {bad}")
        np.savez_compressed(out / f"{s}.npz", **tensors[s])
        m = trajectory_meta(d)
        assert np.array_equal(m["stay_id"].values, tensors[s]["stay_id"])
        m.to_csv(out / f"meta_{s}.csv", index=False)
        meta["counts"][s] = {"stays": int(len(tensors[s]["length"])),
                             "transitions": int(tensors[s]["valid"].sum()),
                             "mortality": float(tensors[s]["died"].mean())}
    with open(out / "preprocessor.pkl", "wb") as f:
        pickle.dump(pre, f)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # --------------------------------------------------------
    # Action distribution (5 x 5) — training vs eICU
    # --------------------------------------------------------
    sns.set_theme(style="white", context="paper", font_scale=1.1)
    fig_, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    counts = {}
    for ax, s, title in [(axes[0], "train", "MIMIC-IV (train)"), (axes[1], "eicu", "eICU-CRD")]:
        tz = tensors[s]
        valid = tz["valid"] > 0
        grid = np.zeros((5, 5))
        np.add.at(grid, (tz["v"][valid], tz["f"][valid]), 1)
        grid = 100 * grid / grid.sum()
        counts[s] = grid
        sns.heatmap(grid, annot=True, fmt=".1f", cmap="Blues", ax=ax, cbar=False,
                    xticklabels=[f"F{i}" for i in range(5)], yticklabels=[f"V{i}" for i in range(5)])
        ax.set_xlabel("IV fluid bin")
        ax.set_ylabel("Vasopressor bin")
        ax.set_title(f"Clinician dose distribution (%) — {title}")
    plt.tight_layout()
    plt.savefig(fig / "action_heatmap.png", dpi=200)
    plt.close()
    pd.DataFrame({f"{s}_V{v}_F{f}": [counts[s][v, f]] for s in counts
                  for v in range(5) for f in range(5)}).T.rename(columns={0: "%"}).to_csv(
        res / "action_counts.csv")

    # --------------------------------------------------------
    # Reward analysis (Contribution A): do intermediate terms dominate the outcome,
    # and does the original reward penalise starting vasopressors?
    # --------------------------------------------------------
    tz = tensors["train"]
    valid = tz["valid"] > 0
    terminal = (tz["r_terminal"] * valid).sum(1)
    intermediate = ((tz["r_original"] - tz["r_terminal"]) * valid).sum(1)
    inter_step = (tz["r_original"] - tz["r_terminal"])
    start_vaso = valid & (tz["v"] > 0) & (tz["vaso_prev"] == 0)
    no_vaso = valid & (tz["v"] == 0) & (tz["vaso_prev"] == 0)
    analysis = pd.DataFrame({
        "metric": ["trajectories",
                   "|sum of intermediate terms| > 15 (outweighs outcome)",
                   "survivors whose original return is negative",
                   "median |sum of intermediate terms|",
                   "mean intermediate reward when STARTING a vasopressor",
                   "mean intermediate reward when NOT starting (no vasopressor before)",
                   "corr(original return, survival)",
                   "corr(shaped return, survival)"],
        "value": [len(terminal),
                  float((np.abs(intermediate) > cfg["reward"]["terminal"]).mean()),
                  float(((terminal > 0) & ((tz["r_original"] * valid).sum(1) < 0)).sum()
                        / max((terminal > 0).sum(), 1)),
                  float(np.median(np.abs(intermediate))),
                  float(inter_step[start_vaso].mean()) if start_vaso.any() else np.nan,
                  float(inter_step[no_vaso].mean()) if no_vaso.any() else np.nan,
                  float(np.corrcoef((tz["r_original"] * valid).sum(1), 1 - tz["died"])[0, 1]),
                  float(np.corrcoef((tz["r_shaped"] * valid).sum(1), 1 - tz["died"])[0, 1])],
    })
    analysis.to_csv(res / "reward_analysis.csv", index=False)
    print(analysis.to_string(index=False))

    fig_, ax = plt.subplots(figsize=(6.5, 4))
    for died, color, lab in [(0, "#3b8a5a", "survived (+15)"), (1, "#b23a48", "died (−15)")]:
        ax.hist(intermediate[tz["died"] == died], bins=50, alpha=0.6, color=color, label=lab)
    for x in (-15, 15):
        ax.axvline(x, ls="--", c="k", lw=1)
    ax.set_xlabel("Sum of intermediate reward terms per stay (original Eq. 1)")
    ax.set_ylabel("Stays")
    ax.set_title("Intermediate penalties vs the ±15 outcome reward (MIMIC-IV train)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig / "reward_terms.png", dpi=200)
    plt.close()

    print("\n" + json.dumps(meta["counts"], indent=2))
    print(f"✓ tensors -> {out}")


if __name__ == "__main__":
    main()
