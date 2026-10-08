"""
Step 22 — The deviation–benefit frontier of D re-anchored to the corrected clinician model
(adopted for the manuscript on 2026-10-08: it replaces the frontier of runs 3–4).

s21 re-evaluated every saved policy with the corrected clinician model (V5 of s17). The D policies of runs
3–4 were anchored to the ORIGINAL clinician model (π_D ∝ π̂_b(old) e^{S/τ}) and evaluated with the same
model, so that model's errors cancelled in the importance weights; evaluated with the corrected model the
same policies rest on 7–15 effective patients — they were close to the old model, not to the clinicians.
This step rebuilds D exactly as before (the same saved "+ A + B + C" Q-ensembles, the same κ, δ_D, n_min
and τ per seed) but anchored to the corrected model, and evaluates it with the corrected model, the same
estimators, bootstrap seeds and paired references as s21.

Outputs: results/<ds>/evaluation_v5_reanchored/{runs/, summary_<split>.csv, ...}
         results/<ds>/evaluation_v5_combined/summary_<split>.csv — the manuscript's tables: every method
         from s21, with the rows of D replaced by the re-anchored D

    python pipeline/s22_frontier_v5.py            # 5 workers (one per seed)
    python pipeline/s22_frontier_v5.py --combine  # only rebuild the combined tables
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rlsepsis.algos.q_learning import anchored_policy, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path  # noqa: E402
from rlsepsis.eval.ope import evaluate, subset_estimates  # noqa: E402
from rlsepsis.eval.safety import discordance, safety_metrics  # noqa: E402
from rlsepsis.io import load_split, load_Z, states  # noqa: E402
from rlsepsis.models.networks import QEnsemble  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402
import s08_evaluate as s08  # noqa: E402
from s07_train_policies import METHODS  # noqa: E402

D_METHODS = [k for k in METHODS if k == "ours_full" or k.startswith("frontier_tau")]


def worker(cfg, seed, dev):
    ds = cfg["dataset"]
    ev = cfg["evaluation"]
    g_eval = ev["gamma_eval"]
    proc = path(cfg, "processed", ds)
    ev5 = path(cfg, "results", ds, "evaluation_v5")
    out_dir = path(cfg, "results", ds, "evaluation_v5_reanchored")
    run_dir = path(cfg, "results", ds, "evaluation_v5_reanchored", "runs")
    splits = s08.SPLITS
    data = {s: load_split(cfg, s) for s in splits}
    S_fqe = states(cfg, data, "ZX")
    Zs = {s: load_Z(cfg, s) for s in splits}
    pib = {s: np.load(path(cfg, "processed", ds, "pib_v5") / f"pib_{s}.npy") for s in splits}
    nhat = {s: np.load(proc / f"nhat_{s}.npy") for s in splits}
    qdead = {s: np.load(proc / f"qdead_{s}.npy") for s in splits}
    groups = {s: s08.subgroup_masks(pd.read_csv(proc / f"meta_{s}.csv"), s) for s in splits}
    ref = {s: dict(np.load(ev5 / f"reference_{s}_seed{seed}.npz")) for s in splits}   # from s21

    q = cfg["qnet"]
    model = QEnsemble(5, Zs["test"].shape[-1], head="factored", interaction=True, hidden=q["hidden"],
                      layers=q["layers"]).to(dev)
    model.load_state_dict(torch.load(path(cfg, "models", ds, "policies", "ours_ABC") / f"seed{seed}.pt",
                                     map_location=dev))
    model.eval()
    qv = {s: q_values(model, Zs[s], dev) for s in splits}
    for key in D_METHODS:
        m = METHODS[key]
        log = json.loads((path(cfg, "results", ds, "policies") / key / f"seed{seed}.json").read_text(encoding="utf-8"))
        for split in splits:
            if split == "eicu_all" and key not in s08.EICU_ALL_METHODS:
                continue
            out = run_dir / f"{key}_seed{seed}_{split}.json"
            if out.exists():
                continue
            d = data[split]
            pi, defer = anchored_policy(*qv[split], pib[split], nhat[split], log["kappa"], log["tau"],
                                        log["n_min"], qdead[split], log["delta"])
            pi_e = np.where(defer[..., None], pib[split], pi).astype(np.float32)
            a = pi_e.argmax(-1)
            ope, aux = evaluate(S_fqe[split], d, pi_e, pib[split], g_eval, dev, ev["fqe_steps"],
                                n_boot=ev["bootstrap"], seed=seed, boot_seed=s08.BOOT_SEED[split], ref=ref[split])
            saf = safety_metrics(pi_e, a, pib[split], qdead[split], d, aux["V0"], cfg, cfg["deadend"]["delta"])
            disc = discordance(a, d)
            disc.pop("curve", None)
            nb = ev["bootstrap"] if key in s08.SUBGROUP_CI_METHODS else 0
            sub = {g: subset_estimates(aux, d, mask, g_eval, ref=ref[split], n_boot=nb,
                                       boot_seed=s08.BOOT_SEED[split])
                   for g, mask in groups[split].items()}
            sub = {g: v for g, v in sub.items() if v is not None}
            boot = {f"all__{k}": v.astype(np.float32) for k, v in aux["replicates"].items()}
            for g, v in sub.items():
                for k, arr in v.pop("_replicates", {}).items():
                    boot[f"sub__{g}__{k}"] = arr.astype(np.float32)
            np.savez(run_dir / f"{key}_seed{seed}_{split}_boot.npz", **boot)
            row = {"method": key, "label": m["label"], "group": m["group"], "seed": seed, "train_seed": seed,
                   "split": split, "defer_rate": float(defer[d["valid"] > 0].mean()), **ope, **saf, **disc,
                   "subgroups": sub}
            out.write_text(json.dumps(row, indent=2, default=float))
            print(f"  {m['label']:<32} seed {seed} {split:<8} Δ {ope['rWDR']:+5.2f} "
                  f"[{ope['rWDR_lo']:+5.2f}, {ope['rWDR_hi']:+5.2f}]  ESS {ope['ESS']:8.1f}  "
                  f"defer {row['defer_rate']:.3f}", flush=True)


def combine(cfg):
    """The manuscript's tables: every method of s21, with the rows of D replaced by the re-anchored D."""
    ds = cfg["dataset"]
    ev5, ev_re = path(cfg, "results", ds, "evaluation_v5"), path(cfg, "results", ds, "evaluation_v5_reanchored")
    out_dir = path(cfg, "results", ds, "evaluation_v5_combined")
    for f in sorted(ev5.glob("summary_*.csv")):
        base, re_d = pd.read_csv(f), pd.read_csv(ev_re / f.name)
        comb = pd.concat([base[~base["method"].isin(re_d["method"])], re_d], ignore_index=True)
        comb.to_csv(out_dir / f.name, index=False)
        print(f"  {out_dir / f.name}: {len(comb)} methods, D re-anchored", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--combine", action="store_true", help="only rebuild the combined tables")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config()
    if args.combine:
        combine(cfg)
        return
    dev = device()
    if args.worker:
        for seed in args.seeds:
            worker(cfg, seed, dev)
        return
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    if not run_workers(Path(__file__), seeds):
        sys.exit(1)
    s08.summarize(cfg, ev_dir=path(cfg, "results", cfg["dataset"], "evaluation_v5_reanchored"))
    combine(cfg)


if __name__ == "__main__":
    main()
