"""
Step 08 — Evaluate every trained policy ONCE on the held-out MIMIC-IV test split and on eICU-CRD
(blueprint Sect. 10; strategy doc Sect. 4–5).

  OPE      WIS (+ESS), FQE, WDR on the undiscounted outcome, and PAIRED differences on identical
           resamples to (i) the clinicians' observed outcome and (ii) the clinicians' policy π̂_b
           evaluated with the SAME estimator (primary) -> estimated mortality and Δ mortality.
           Every evaluation seed k re-fits FQE and is compared with the reference fitted with the
           same seed; single-policy methods (naive rules, clinicians, behaviour cloning) are
           evaluated under all seeds too. The reported 95 % CI combines patient resampling with
           the spread between seeds (FQE re-fits + training randomness) — see combine_seeds().
  Safety   CVaR, OOD rate, extreme-dose rate, dead-end rate, dose distance (expectations under π)
  Eq. 21   severity-adjusted discordance
  Groups   sex, age, race, heart failure, renal disease, septic shock, SOFA tertiles; eICU hospitals
           (95 % CIs, resampling within the subgroup, for SUBGROUP_CI_METHODS)

Splits: test (MIMIC-IV), eicu (quality-filtered hospitals, primary external), eicu_all (all
hospitals; sensitivity, main methods only).

Outputs
  results/<dataset>/evaluation/reference_<split>_seed<k>.npz         clinicians' π̂_b under FQE/WDR
  results/<dataset>/evaluation/runs/<method>_seed<k>_<split>.json   one per run (resumable)
  results/<dataset>/evaluation/runs/<method>_seed<k>_<split>_boot.npz   paired bootstrap replicates
  results/<dataset>/evaluation/summary_<split>.csv                   seed mean, combined 95 % CIs
  results/<dataset>/evaluation/subgroups_<split>.csv, all_runs.csv, discordance_curves.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.q_learning import epsilon_greedy  # noqa: E402
from rlsepsis.config import device, load_config, path  # noqa: E402
from rlsepsis.eval.ope import (  # noqa: E402
    clinician_reference, combine_seeds, evaluate, subset_estimates,
)
from rlsepsis.eval.safety import discordance, safety_metrics  # noqa: E402
from rlsepsis.io import load_split, states  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s07_train_policies import METHODS  # noqa: E402

SPLITS = {"test": "MIMIC-IV test", "eicu": "eICU-CRD (external, quality-filtered)",
          "eicu_all": "eICU-CRD (external, all hospitals)"}
BOOT_SEED = {"test": 11, "eicu": 12, "eicu_all": 13}       # shared by all methods -> paired
EICU_ALL_METHODS = {"clinicians", "bc", "ddqn", "ai_clinician", "cql_spec", "spibb",
                    "ours_ABC_DE", "ours_full", "ours_cert"}
SUBGROUP_CI_METHODS = {"ours_full", "ours_cert", "ours_ABC_DE", "spibb", "cql_spec", "clinicians"}
SINGLE_POLICY = ("naive", "clinician", "bc")      # one policy; evaluated under every FQE seed
DELTAS = [f"{p}{k}" for p in ("d", "r") for k in ("WIS", "FQE", "WDR")]
ESTIMATORS = ("WIS", "FQE", "WDR")
METRICS = ["WDR", "FQE", "WIS", "ESS", "dWDR", "dFQE", "dWIS", "rWDR", "rFQE", "rWIS",
           "P_better_WDR", "P_better_rWDR", "P_better_rFQE", "CVaR", "OOD_rate",
           "Extreme_dose_rate", "Deadend_rate", "Dose_distance", "TV_clinician", "Agreement",
           "beta1", "Observed"]


def subgroup_masks(meta, split):
    g = {"Female": meta["gender"] == 0, "Male": meta["gender"] == 1,
         "Age < 65": meta["age"] < 65, "Age ≥ 65": meta["age"] >= 65,
         "Heart failure": meta["chf"] == 1, "Renal disease": meta["renal"] == 1,
         "Septic shock at onset": meta["shock_at_onset"].astype(bool),
         "No shock at onset": ~meta["shock_at_onset"].astype(bool)}
    for r in sorted(meta["race"].unique()):
        g[f"Race: {r}"] = meta["race"] == r
    t1, t2 = meta["sofa0"].quantile([1 / 3, 2 / 3])
    g["SOFA tertile 1"] = meta["sofa0"] <= t1
    g["SOFA tertile 2"] = (meta["sofa0"] > t1) & (meta["sofa0"] <= t2)
    g["SOFA tertile 3"] = meta["sofa0"] > t2
    if split.startswith("eicu"):
        counts = meta["hospital_id"].value_counts()
        for h in counts[counts >= 30].index:
            g[f"Hospital {h}"] = meta["hospital_id"] == h
    return {k: v.values for k, v in g.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fqe-steps", type=int, help="override (smoke tests only)")
    ap.add_argument("--boot", type=int, help="override (smoke tests only)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not args.worker:
        seeds = args.seeds if args.seeds is not None else load_config()["seeds"]
        extra = ["--fqe-steps", str(args.fqe_steps)] if args.fqe_steps else []
        extra += ["--boot", str(args.boot)] if args.boot else []
        if not run_workers(Path(__file__), seeds, extra):
            sys.exit(1)
        summarize(load_config())
        return

    cfg = load_config()
    ds = cfg["dataset"]
    dev = device()
    ev = cfg["evaluation"]
    if args.fqe_steps:
        ev["fqe_steps"] = args.fqe_steps
    if args.boot:
        ev["bootstrap"] = args.boot
    g_eval = ev["gamma_eval"]
    proc = path(cfg, "processed", ds)
    pol_dir = path(cfg, "results", ds, "policies")
    run_dir = path(cfg, "results", ds, "evaluation", "runs")

    data = {s: load_split(cfg, s) for s in SPLITS}
    S_fqe = states(cfg, data, "ZX")
    pib = {s: np.load(proc / f"pib_{s}.npy") for s in SPLITS}
    qdead = {s: np.load(proc / f"qdead_{s}.npy") for s in SPLITS}
    groups = {s: subgroup_masks(pd.read_csv(proc / f"meta_{s}.csv"), s) for s in SPLITS}
    ev_dir = path(cfg, "results", ds, "evaluation")

    for seed in args.seeds:
        ref = make_references(cfg, data, S_fqe, pib, seed, dev)
        for key, m in METHODS.items():
            files = {int(f.stem.replace("seed", "")): f for f in (pol_dir / key).glob("seed*.npz")}
            if m["kind"] in SINGLE_POLICY and 0 in files:
                f = files[0]                          # same policy, re-evaluated with FQE seed k
            elif seed in files:
                f = files[seed]
            else:
                continue
            pol = np.load(f)
            for split, label in SPLITS.items():
                if split == "eicu_all" and key not in EICU_ALL_METHODS:
                    continue
                out = run_dir / f"{key}_seed{seed}_{split}.json"
                if out.exists():
                    continue
                d = data[split]
                a = pol[f"act_{split}"]
                if key == "clinicians":
                    pi_e = pib[split]                 # exact π̂_b (the saved copy is float16)
                elif f"pi_{split}" in pol.files:
                    pi_e = pol[f"pi_{split}"].astype(np.float32)
                    pi_e /= pi_e.sum(-1, keepdims=True)
                else:
                    pi_e = epsilon_greedy(a, ev["epsilon"])

                ope, aux = evaluate(S_fqe[split], d, pi_e, pib[split], g_eval, dev,
                                    ev["fqe_steps"], n_boot=ev["bootstrap"], seed=seed,
                                    boot_seed=BOOT_SEED[split], ref=ref[split])
                saf = safety_metrics(pi_e, a, pib[split], qdead[split], d, aux["V0"], cfg,
                                     cfg["deadend"]["delta"])
                disc = discordance(a, d)
                curve = disc.pop("curve", None)
                if curve is not None:
                    curve.assign(method=key, seed=seed, split=split).to_csv(
                        run_dir / f"{key}_seed{seed}_{split}_curve.csv", index=False)
                nb = ev["bootstrap"] if key in SUBGROUP_CI_METHODS else 0
                sub = {g: subset_estimates(aux, d, mask, g_eval, ref=ref[split], n_boot=nb,
                                           boot_seed=BOOT_SEED[split])
                       for g, mask in groups[split].items()}
                sub = {g: v for g, v in sub.items() if v is not None}
                # paired bootstrap replicates (aggregate statistics, kept with the run)
                boot = {f"all__{k}": v.astype(np.float32) for k, v in aux["replicates"].items()}
                for g, v in sub.items():
                    for k, arr in v.pop("_replicates", {}).items():
                        boot[f"sub__{g}__{k}"] = arr.astype(np.float32)
                np.savez(run_dir / f"{key}_seed{seed}_{split}_boot.npz", **boot)
                row = {"method": key, "label": m["label"], "group": m["group"], "seed": seed,
                       "train_seed": int(f.stem.replace("seed", "")), "split": split,
                       **ope, **saf, **disc, "subgroups": sub}
                out.write_text(json.dumps(row, indent=2, default=float))
                print(f"  {m['label']:<40} seed {seed} {split:<8} WDR {ope['WDR']:6.2f} "
                      f"(Δ vs π̂_b {ope['rWDR']:+5.2f} [{ope['rWDR_lo']:+5.2f}, "
                      f"{ope['rWDR_hi']:+5.2f}])  ESS {ope['ESS']:8.1f}  "
                      f"OOD {saf['OOD_rate']:.3f}", flush=True)


def make_references(cfg, data, S_fqe, pib, seed, dev):
    """
    The clinicians' policy π̂_b under the same FQE / WDR as every method, fitted with FQE seed k
    for evaluation seed k (one fit per split and seed; cached). Pairing method seed k with
    reference fit k lets the between-seed spread carry the reference's own re-fit noise.
    """
    ev = cfg["evaluation"]
    ev_dir = path(cfg, "results", cfg["dataset"], "evaluation")
    ref = {}
    for s in SPLITS:
        f = ev_dir / f"reference_{s}_seed{seed}.npz"
        if not f.exists():
            np.savez(f, **clinician_reference(S_fqe[s], data[s], pib[s], ev["gamma_eval"], dev,
                                              ev["fqe_steps"], seed=seed))
            print(f"  reference (clinicians' π̂_b, FQE seed {seed}) -> {s}", flush=True)
        ref[s] = dict(np.load(f))
    return ref


def combined(run_dir, recs, prefix, keys):
    """
    Seed-combined estimate and 95 % CI for each Δ in keys (value units).
    recs: one per seed, {"method", "seed", "split", "pt": {key: point estimate}}.
    """
    out = {}
    for k in keys:
        pts, reps = [], []
        for r in recs:
            f = run_dir / f"{r['method']}_seed{r['seed']}_{r['split']}_boot.npz"
            v = r["pt"].get(k)
            if v is None or not f.exists():
                continue
            z = np.load(f)
            if f"{prefix}{k}" in z.files:
                pts.append(float(v))
                reps.append(z[f"{prefix}{k}"])
        if pts and len({len(x) for x in reps}) == 1:
            c = combine_seeds(pts, np.stack(reps))
            out.update({k: c["mean"], f"{k}_lo": c["lo"], f"{k}_hi": c["hi"],
                        f"{k}_sd_boot": c["sd_boot"], f"{k}_sd_between": c["sd_between"]})
            if k in ("rWDR", "rFQE", "dWDR"):
                out["P_better_WDR" if k == "dWDR" else f"P_better_{k}"] = c["p_better"]
    return out


def to_mortality(v, terminal):
    """Undiscounted terminal-only value V = T(1 − 2p)  ->  estimated mortality p."""
    return (terminal - v) / (2 * terminal)


def summarize(cfg, ev_dir=None):
    ds = cfg["dataset"]
    T = cfg["reward"]["terminal"]
    ev_dir = path(cfg, "results", ds, "evaluation") if ev_dir is None else Path(ev_dir)
    run_dir = ev_dir / "runs"
    rows = [json.loads(p.read_text()) for p in sorted(run_dir.glob("*.json"))]
    if not rows:
        print("no evaluation runs found")
        return
    subs = []
    for r in rows:
        for g, v in r.pop("subgroups", {}).items():
            subs.append({"method": r["method"], "label": r["label"], "seed": r["seed"],
                         "split": r["split"], "subgroup": g, **v})
    runs = pd.DataFrame(rows)
    runs.to_csv(ev_dir / "all_runs.csv", index=False)
    parts = sorted(run_dir.glob("*_curve.csv"))
    if parts:
        pd.concat([pd.read_csv(p) for p in parts]).to_csv(ev_dir / "discordance_curves.csv",
                                                          index=False)

    order = {k: i for i, k in enumerate(METHODS)}
    for split in SPLITS:
        r = runs[runs["split"] == split]
        if r.empty:
            continue
        ci_cols = [c for c in r.columns if c.endswith(("_lo", "_hi")) and
                   c.lstrip("dr").split("_")[0] in ESTIMATORS]
        keys = ["method", "label", "group"]
        cols = [c for c in METRICS if c in r.columns]
        summary = r.groupby(keys)[cols + ci_cols].mean().join(
            r.groupby(keys)[cols].std().add_suffix("_sd")).join(
            r.groupby("method")["seed"].nunique().rename("n_seeds"), on="method")
        # replace the per-seed CIs of every Δ by the seed-combined ones (patients + seeds)
        comb = {}
        for (meth, lab, grp), g in r.groupby(keys):
            recs = [{"method": meth, "seed": x["seed"], "split": split,
                     "pt": {k: x.get(k) for k in DELTAS}} for x in g.to_dict("records")]
            comb[(meth, lab, grp)] = combined(run_dir, recs, "all__", DELTAS)
        comb = pd.DataFrame.from_dict(comb, orient="index")
        comb.index = pd.MultiIndex.from_tuples(comb.index, names=keys)
        for c in comb.columns:
            summary[c] = comb[c]
        for k in ESTIMATORS + ("Observed",):
            summary[f"Mort_{k}"] = to_mortality(summary[k], T)
        for k in ESTIMATORS:
            # Δ mortality = −Δ value / (2T); the CI bounds swap.
            # d: vs observed mortality; r: vs the clinicians' policy under the same estimator
            for p in ("d", "r"):
                summary[f"{p}Mort_{k}"] = -summary[f"{p}{k}"] / (2 * T)
                summary[f"{p}Mort_{k}_lo"] = -summary[f"{p}{k}_hi"] / (2 * T)
                summary[f"{p}Mort_{k}_hi"] = -summary[f"{p}{k}_lo"] / (2 * T)
        summary = summary.reset_index().sort_values("method", key=lambda s: s.map(order))
        summary.to_csv(ev_dir / f"summary_{split}.csv", index=False)
        show = summary[["label", "Mort_WDR", "rMort_WDR", "rMort_WDR_lo", "rMort_WDR_hi", "ESS",
                        "OOD_rate", "n_seeds"]].copy()
        for c in ["Mort_WDR", "rMort_WDR", "rMort_WDR_lo", "rMort_WDR_hi"]:
            show[c] = (100 * show[c]).round(2)
        print(f"\n{SPLITS[split]}  (mortality in %, Δ vs clinicians, same estimator)\n"
              + show.round(3).to_string(index=False))

    if subs:
        # seed-combined CIs per subgroup (methods with subgroup replicates)
        sub_comb = []
        for (meth, lab, split), g in runs.groupby(["method", "label", "split"]):
            if meth not in SUBGROUP_CI_METHODS:
                continue
            for name in sorted({x["subgroup"] for x in subs
                                if x["method"] == meth and x["split"] == split}):
                pts = [x for x in subs if x["method"] == meth and x["split"] == split
                       and x["subgroup"] == name]
                recs = [{"method": meth, "seed": x["seed"], "split": split,
                         "pt": {k: x.get(k) for k in DELTAS}} for x in pts]
                c = combined(run_dir, recs, f"sub__{name}__", [k for k in DELTAS if k[0] == "r"]
                             + ["dWDR"])
                if c:
                    sub_comb.append({"method": meth, "split": split, "subgroup": name,
                                     **{f"c_{k}": v for k, v in c.items()}})
        sub_comb = pd.DataFrame(sub_comb)
        sg = pd.DataFrame(subs)
        for k in ESTIMATORS + ("Observed",):
            sg[f"Mort_{k}"] = to_mortality(sg[k], T)
        sg["dMort_WDR"] = sg["Mort_WDR"] - sg["Mort_Observed"]
        cols = {}
        for k in ESTIMATORS:
            if f"{k}_ref" in sg:                        # Δ vs π̂_b, same estimator (all methods)
                sg[f"rMort_{k}"] = -(sg[k] - sg[f"{k}_ref"]) / (2 * T)
                cols[f"rMort_{k}"] = (f"rMort_{k}", "mean")
            for p in ("d", "r"):
                if f"{p}{k}_lo" in sg:                  # CIs (SUBGROUP_CI_METHODS): bounds swap
                    sg[f"{p}Mort_{k}_lo"] = -sg[f"{p}{k}_hi"] / (2 * T)
                    sg[f"{p}Mort_{k}_hi"] = -sg[f"{p}{k}_lo"] / (2 * T)
                    cols.update({c: (c, "mean") for c in (f"{p}Mort_{k}_lo", f"{p}Mort_{k}_hi")})
        agg = sg.groupby(["split", "subgroup", "method", "label"]).agg(
            n=("n", "first"), Mort_Observed=("Mort_Observed", "mean"),
            Mort_WDR=("Mort_WDR", "mean"), dMort_WDR=("dMort_WDR", "mean"), **cols,
            dMort_WDR_sd=("dMort_WDR", "std"), n_seeds=("seed", "nunique")).reset_index()
        if len(sub_comb):
            for k in ESTIMATORS:
                for p in ("r", "d"):
                    if f"c_{p}{k}" in sub_comb:          # value Δ -> mortality Δ, bounds swap
                        sub_comb[f"{p}Mort_{k}"] = -sub_comb[f"c_{p}{k}"] / (2 * T)
                        sub_comb[f"{p}Mort_{k}_lo"] = -sub_comb[f"c_{p}{k}_hi"] / (2 * T)
                        sub_comb[f"{p}Mort_{k}_hi"] = -sub_comb[f"c_{p}{k}_lo"] / (2 * T)
            keep = [c for c in sub_comb.columns if "Mort_" in c]
            agg = agg.merge(sub_comb[["method", "split", "subgroup"] + keep],
                            on=["method", "split", "subgroup"], how="left", suffixes=("", "_comb"))
            for c in keep:                    # prefer the seed-combined value where it exists
                if f"{c}_comb" in agg:
                    agg[c] = agg[f"{c}_comb"].combine_first(agg[c])
                    agg = agg.drop(columns=f"{c}_comb")
        for split in SPLITS:
            agg[agg["split"] == split].to_csv(ev_dir / f"subgroups_{split}.csv", index=False)


if __name__ == "__main__":
    main()
