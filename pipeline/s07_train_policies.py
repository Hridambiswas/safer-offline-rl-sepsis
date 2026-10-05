"""
Step 07 — Train every policy (blueprint Sect. 9.4, 9.5, 11; strategy doc Sect. 5).

Baselines from prior work, the ablation ladder, and the final method. Each learned method is
trained with 5 seeds (one parallel worker process per seed). Checkpoints and every decision-rule
hyperparameter are selected on VALIDATION only; the test sets are not touched here.

  checkpoints, κ, δ        validation FQE (terminal-only outcome, γ_eval)
  final method τ, n_min    validation 95 % lower bound of the improvement over clinicians (WDR)

Output per method and seed:
  results/<dataset>/policies/<key>/seed<k>.npz   act_<split> (recommended dose) and, for
                                                 stochastic policies, pi_<split> (probabilities)
  results/<dataset>/policies/<key>/seed<k>.json  training log and selected hyperparameters
Finished runs are skipped, so the step can be resumed.

    python pipeline/s07_train_policies.py                 # all methods, seeds in parallel
    python pipeline/s07_train_policies.py --only ours_full
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.baselines import (  # noqa: E402
    AIClinician, spibb_policy, train_bcq, train_iql, train_spibb,
)
from rlsepsis.algos.q_learning import (  # noqa: E402
    Transitions, anchored_policy, epsilon_greedy, greedy_actions, q_values, train_q,
)
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.eval.ope import evaluate, fqe  # noqa: E402
from rlsepsis.io import load_split, states  # noqa: E402
from rlsepsis.models.networks import N_ACTIONS, QEnsemble  # noqa: E402
from rlsepsis.parallel import run_workers  # noqa: E402

ENS = {"head": "factored", "ensemble": 5}

# ------------------------------------------------------------
# Method registry
#   state:  'X' snapshot features (replication spec) | 'Z' frozen GRU history embedding
#   reward: 'r_original' (Eq. 1) | 'r_shaped' (Eq. 5, Contribution A)
# ------------------------------------------------------------
METHODS = {
    # --- naive / reference ---
    "random":        {"label": "Random", "group": "Naive", "kind": "naive"},
    "max_dose":      {"label": "Always max dose", "group": "Naive", "kind": "naive"},
    "most_frequent": {"label": "Most frequent dose", "group": "Naive", "kind": "naive"},
    "clinicians":    {"label": "Clinicians (observed)", "group": "Clinicians", "kind": "clinician"},
    "bc":            {"label": "Behaviour cloning", "group": "Imitation", "kind": "bc"},

    # --- prior work, re-implemented on identical data ---
    "ddqn":          {"label": "Dueling DDQN (Raghu 2017)", "group": "Prior work", "kind": "q",
                      "state": "X", "reward": "r_original",
                      "spec": {"head": "dueling", "alpha_mode": None}},
    "ai_clinician":  {"label": "AI Clinician (Komorowski 2018)", "group": "Prior work",
                      "kind": "ai_clinician", "state": "X"},
    "cql_spec":      {"label": "CQL α=0.1 (Kaushik 2022; spec)", "group": "Prior work", "kind": "q",
                      "state": "X", "reward": "r_original",
                      "spec": {"head": "plain", "alpha_mode": "global"}},
    "factored_cql":  {"label": "Factored CQL (Tang 2022)", "group": "Prior work", "kind": "q",
                      "state": "X", "reward": "r_original",
                      "spec": {"head": "factored", "interaction": False, "alpha_mode": "global"}},
    "bcq":           {"label": "Discrete BCQ (Fujimoto 2019)", "group": "Prior work",
                      "kind": "bcq", "state": "Z", "reward": "r_original"},
    "iql":           {"label": "Discrete IQL (Kostrikov 2022)", "group": "Prior work",
                      "kind": "iql", "state": "Z", "reward": "r_original"},
    "spibb":         {"label": "SPIBB-DQN (Laroche 2019)", "group": "Prior work",
                      "kind": "spibb", "state": "Z", "reward": "r_original"},

    # --- ablation ladder ---
    "ours_gru":      {"label": "+ GRU encoder", "group": "Ours (ablation)", "kind": "q",
                      "state": "Z", "reward": "r_original",
                      "spec": {"head": "factored", "alpha_mode": "global"}},
    "ours_ens":      {"label": "+ ensemble", "group": "Ours (ablation)", "kind": "q",
                      "state": "Z", "reward": "r_original",
                      "spec": {**ENS, "alpha_mode": "global"}},
    "ours_A":        {"label": "+ A (shaped reward)", "group": "Ours (ablation)", "kind": "q",
                      "state": "Z", "reward": "r_shaped",
                      "spec": {**ENS, "alpha_mode": "global"}},
    "ours_AB_dens":  {"label": "+ A + B (density)", "group": "Ours (ablation)", "kind": "q",
                      "state": "Z", "reward": "r_shaped",
                      "spec": {**ENS, "alpha_mode": "density"}},
    "ours_AB_ens":   {"label": "+ A + B (ensemble std)", "group": "Ours (ablation)", "kind": "q",
                      "state": "Z", "reward": "r_shaped",
                      "spec": {**ENS, "alpha_mode": "ensemble"}},
    "ours_AB_bound": {"label": "+ A + B (bound-matched)", "group": "Ours (ablation)", "kind": "q",
                      "state": "Z", "reward": "r_shaped",
                      "spec": {**ENS, "alpha_mode": "bound"}},
    "ours_ABC":      {"label": "+ A + B + C", "group": "Ours (ablation)", "kind": "q",
                      "state": "Z", "reward": "r_shaped",
                      "spec": {**ENS, "alpha_mode": "bound", "dose_aware": True}},
    "ours_ABC_DE":   {"label": "+ dead-end filter (blueprint full)", "group": "Ours (ablation)",
                      "kind": "q", "state": "Z", "reward": "r_shaped", "reuse": "ours_ABC",
                      "deadend": True, "spec": {**ENS, "alpha_mode": "bound", "dose_aware": True}},
    "ours_full":     {"label": "Ours (final): + certified deferral D", "group": "Ours",
                      "kind": "q", "state": "Z", "reward": "r_shaped", "reuse": "ours_ABC",
                      "deadend": True, "anchored": True,
                      "spec": {**ENS, "alpha_mode": "bound", "dose_aware": True}},
}

# --- Contribution D with the high-confidence certificate (Theorem 1): produced by s12_certify.py
METHODS["ours_cert"] = {"label": "Ours (certified D, Theorem 1)", "group": "Ours", "kind": "certified"}

# --- deviation–benefit frontier of Contribution D (descriptive, never used for selection):
#     the final method with κ, δ, n_min as selected on validation, at fixed temperatures τ
for _tau in load_config()["evaluation"]["tau_frontier"]:
    METHODS[f"frontier_tau{_tau:g}".replace(".", "p")] = {     # no '.' in folder names
        "label": f"Ours, τ = {_tau:g}", "group": "Frontier", "kind": "q", "state": "Z",
        "reward": "r_shaped", "reuse": "ours_ABC", "deadend": True, "anchored": True,
        "fixed_tau": float(_tau), "spec": {**ENS, "alpha_mode": "bound", "dose_aware": True}}

EVAL_SPLITS = ["val", "test", "eicu", "eicu_all"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="method keys to run")
    ap.add_argument("--steps", type=int, help="override training steps (smoke tests only)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if not args.worker:                                  # one parallel worker per seed
        seeds = args.seeds if args.seeds is not None else load_config()["seeds"]
        extra = ["--only", *args.only] if args.only else []
        extra += ["--steps", str(args.steps)] if args.steps else []
        sys.exit(0 if run_workers(Path(__file__), seeds, extra) else 1)

    cfg = load_config()
    if args.steps:
        cfg["qnet"]["train_steps"] = args.steps
        cfg["qnet"]["eval_every"] = max(1, args.steps // 2)
        cfg["deadend"]["train_steps"] = args.steps
        cfg["evaluation"]["fqe_select_steps"] = max(50, args.steps // 4)
    ds = cfg["dataset"]
    dev = device()
    ev = cfg["evaluation"]
    g_eval = ev["gamma_eval"]
    splits = ["train"] + EVAL_SPLITS
    data = {s: load_split(cfg, s) for s in splits}
    S = {k: states(cfg, data, k) for k in ("X", "Z", "ZX")}
    proc = path(cfg, "processed", ds)
    qdead = {s: np.load(proc / f"qdead_{s}.npy") for s in EVAL_SPLITS}
    pib = {s: np.load(proc / f"pib_{s}.npy") for s in splits}
    nhat = {s: np.load(proc / f"nhat_{s}.npy") for s in splits}

    def val_fqe(pi_val, seed):
        """Checkpoint / κ / δ selection: validation FQE value of the policy."""
        _, V = fqe(S["ZX"]["val"], data["val"], pi_val, g_eval, dev,
                   steps=ev["fqe_select_steps"], seed=seed)
        return float(V[:, 0].mean())

    def val_lcb(pi_val, seed):
        """Final-method selection: 95 % lower bound of the improvement over clinicians."""
        point, _ = evaluate(S["ZX"]["val"], data["val"], pi_val, pib["val"], g_eval, dev,
                            ev["fqe_select_steps"], n_boot=200, seed=seed, boot_seed=1)
        return point["dWDR_lo"], point

    trans_cache = {}

    def transitions(state, reward):
        k = (state, reward)
        if k not in trans_cache:
            extras = {"nhat": nhat["train"], "pib": pib["train"]} if state == "Z" else None
            trans_cache[k] = Transitions(S[state]["train"], data["train"], reward, extras).to(dev)
        return trans_cache[k]

    seeds = args.seeds
    keys = args.only or list(METHODS)
    for key in keys:
        m = METHODS[key]
        if m["kind"] == "certified":                     # built by s12 from ours_ABC
            continue
        out_dir = path(cfg, "results", ds, "policies", key)
        model_dir = path(cfg, "models", ds, "policies", key)
        stochastic_training = m["kind"] in ("q", "bcq", "iql", "spibb", "ai_clinician")
        for seed in (seeds if stochastic_training else [s for s in seeds if s == 0]):
            out = out_dir / f"seed{seed}.npz"
            if out.exists():
                print(f"  [skip] {key} seed {seed} (done)")
                continue
            set_seed(seed)
            started = time.time()
            print(f"\n  ▶ {m['label']}  [seed {seed}]", flush=True)
            log = {"method": key, "label": m["label"], "seed": seed}
            acts, probs = {}, {}

            if m["kind"] == "naive":
                for s in EVAL_SPLITS:
                    shape = data[s]["a"].shape
                    if key == "random":
                        probs[s] = np.full(shape + (N_ACTIONS,), 1.0 / N_ACTIONS, np.float32)
                        acts[s] = np.random.default_rng(seed).integers(0, N_ACTIONS, shape)
                    elif key == "max_dose":
                        acts[s] = np.full(shape, N_ACTIONS - 1)
                    else:
                        tr = data["train"]
                        mode = np.bincount(tr["a"][tr["valid"] > 0], minlength=N_ACTIONS).argmax()
                        acts[s] = np.full(shape, mode)

            elif m["kind"] == "clinician":
                for s in EVAL_SPLITS:
                    acts[s], probs[s] = data[s]["a"], pib[s]

            elif m["kind"] == "bc":
                acts = {s: pib[s].argmax(-1) for s in EVAL_SPLITS}

            elif m["kind"] == "ai_clinician":
                aic = AIClinician(cfg["baselines"]["ai_clinician_clusters"], cfg["gamma"],
                                  cfg["reward"]["terminal"], seed=seed)
                aic.fit(S["X"]["train"], data["train"])
                acts = {s: aic.actions(S["X"][s], data[s]) for s in EVAL_SPLITS}
                with open(model_dir / f"seed{seed}.pkl", "wb") as f:
                    pickle.dump(aic, f)

            elif m["kind"] == "spibb":
                tr = transitions("Z", m["reward"])
                n_sa = tr.nhat * np.take_along_axis(tr.pib, tr.a[:, None], 1)[:, 0]
                n_wedge = float(np.quantile(n_sa, 0.25))
                log["n_wedge"] = n_wedge

                def spibb_pi(model, split):
                    mu, _ = q_values(model, S["Z"][split], dev)
                    return spibb_policy(mu, pib[split], nhat[split][..., None] * pib[split],
                                        n_wedge).astype(np.float32)

                model = train_spibb(tr, cfg, dev, n_wedge, seed=seed,
                                    select=lambda mdl: val_fqe(spibb_pi(mdl, "val"), seed))
                for s in EVAL_SPLITS:
                    probs[s] = spibb_pi(model, s)
                    acts[s] = probs[s].argmax(-1)
                torch.save(model.state_dict(), model_dir / f"seed{seed}.pt")

            else:
                st = m["state"]
                trans = transitions(st, m["reward"])

                def greedy(model, split, kappa=0.0, delta=None):
                    mu, sd = q_values(model, S[st][split], dev)
                    qd = qdead[split] if delta is not None else None
                    return greedy_actions(mu, sd, kappa, qd, delta)

                ensemble = m.get("spec", {}).get("ensemble", 1) > 1
                kappa0 = cfg["cql"]["kappa"] if ensemble else 0.0

                def select(model):
                    return val_fqe(epsilon_greedy(greedy(model, "val", kappa0), ev["epsilon"]), seed)

                reuse = path(cfg, "models", ds, "policies", m.get("reuse", "-"), f"seed{seed}.pt")
                if m.get("reuse"):
                    if not reuse.exists():
                        raise FileNotFoundError(f"{m['reuse']} must be trained before {key}")
                    sp = m["spec"]
                    model = QEnsemble(sp.get("ensemble", 1), trans.s.shape[1], head=sp["head"],
                                      interaction=sp.get("interaction", True),
                                      hidden=cfg["qnet"]["hidden"],
                                      layers=cfg["qnet"]["layers"]).to(dev)
                    model.load_state_dict(torch.load(reuse, map_location=dev))
                    model.eval()
                    log["reused_model"] = m["reuse"]
                elif m["kind"] == "q":
                    spec = dict(m["spec"])
                    spec.setdefault("alpha0", cfg["cql"]["alpha0"])
                    if spec.get("dose_aware"):
                        spec["lambda_f"] = cfg["cql"]["lambda_fluid"]
                        spec["lambda_v"] = cfg["cql"]["lambda_vaso"]
                    model, hist = train_q(spec, trans, cfg, dev, seed=seed, select=select)
                    log["history"] = hist
                elif m["kind"] == "bcq":
                    model = train_bcq(trans, cfg, dev, seed=seed, select=select)
                else:
                    model = train_iql(trans, cfg, dev, seed=seed, select=select)

                # --- decision-rule hyperparameters, validation only ---
                kappa, delta = kappa0, None
                fixed_tau = m.get("fixed_tau")
                if fixed_tau is not None:
                    # frontier: everything as selected on validation for the final method,
                    # except the temperature τ
                    sel = json.loads((out_dir.parent / "ours_full" / f"seed{seed}.json").read_text())
                    kappa, delta = sel["kappa"], sel["delta"]
                else:
                    if ensemble:
                        scores = {k: val_fqe(epsilon_greedy(greedy(model, "val", k), ev["epsilon"]),
                                             seed)
                                  for k in ev["kappa_grid"]}
                        kappa = max(scores, key=scores.get)
                        log["kappa_val_fqe"] = scores
                    if m.get("deadend"):
                        scores = {dl: val_fqe(epsilon_greedy(greedy(model, "val", kappa, dl),
                                                             ev["epsilon"]), seed)
                                  for dl in ev["delta_grid"]}
                        delta = max(scores, key=scores.get)
                        log["delta_val_fqe"] = scores
                log.update({"kappa": kappa, "delta": delta})

                if m.get("anchored"):
                    q_split = {s: q_values(model, S[st][s], dev) for s in EVAL_SPLITS}
                    if fixed_tau is not None:
                        tau, n_min = fixed_tau, sel["n_min"]
                        log.update({"tau": tau, "n_min": n_min, "selection": "ours_full (val)"})
                    else:
                        # Contribution D: τ and the coverage threshold maximise the validation
                        # 95 % lower bound of the improvement over clinicians
                        train_n = nhat["train"][data["train"]["valid"] > 0]
                        n_grid = [0.0] + [float(np.quantile(train_n, qq)) for qq in (0.10, 0.25)]
                        best, table = None, {}
                        for tau in ev["tau_grid"]:
                            for n_min in n_grid:
                                pi_val, defer = anchored_policy(*q_split["val"], pib["val"],
                                                                nhat["val"], kappa, tau, n_min,
                                                                qdead["val"], delta)
                                lcb, point = val_lcb(pi_val, seed)
                                v = data["val"]["valid"] > 0
                                table[f"tau={tau}|n_min={n_min:.1f}"] = {
                                    "dWDR_lo": lcb, "dWDR": point["dWDR"], "ESS": point["ESS"],
                                    "defer_rate": float(defer[v].mean())}
                                if best is None or lcb > best[0]:
                                    best = (lcb, tau, n_min)
                        _, tau, n_min = best
                        log.update({"tau": tau, "n_min": n_min, "anchored_val": table})
                    for s in EVAL_SPLITS:
                        probs[s], defer = anchored_policy(*q_split[s], pib[s], nhat[s], kappa,
                                                          tau, n_min, qdead[s], delta)
                        acts[s] = probs[s].argmax(-1)
                        v = data[s]["valid"] > 0
                        log[f"defer_rate_{s}"] = float(defer[v].mean())
                        log[f"changed_rate_{s}"] = float((acts[s] != data[s]["a"])[v].mean())
                        # vs the clinician MODEL's most likely dose: what the policy itself changes
                        # (changed_rate also counts the clinician model's own top-1 errors)
                        log[f"changed_vs_model_{s}"] = float(
                            (acts[s] != pib[s].argmax(-1))[v].mean())
                else:
                    acts = {s: greedy(model, s, kappa, delta) for s in EVAL_SPLITS}

                if not m.get("reuse"):
                    torch.save(model.state_dict(), model_dir / f"seed{seed}.pt")

            save = {f"act_{s}": np.asarray(a, np.int64) for s, a in acts.items()}
            save.update({f"pi_{s}": p.astype(np.float16) for s, p in probs.items()})
            log["minutes"] = round((time.time() - started) / 60, 2)
            np.savez_compressed(out, **save)
            (out_dir / f"seed{seed}.json").write_text(json.dumps(log, indent=2, default=float))
            extra = ""
            if "kappa" in log:
                extra = f"  (κ={log['kappa']}, δ={log.get('delta')}"
                extra += f", τ={log['tau']}, n_min={log['n_min']:.1f})" if "tau" in log else ")"
            print(f"    done in {log['minutes']} min{extra}", flush=True)


if __name__ == "__main__":
    main()
