"""
Step 06 — Support models shared by training and evaluation (blueprint Sect. 9.3 ③ ④, Sect. 6).

  ③ clinician model π̂_b on the frozen encoder state (MIMIC-IV train, calibrated on val);
     for eICU a separate 5-fold cross-fitted model (eICU clinicians differ)
  ④ dead-end network Q_D (reward −1 at death, γ = 1)
  coverage n̂(s) of every state relative to MIMIC-IV training states

Outputs
  models/<dataset>/{behavior.pt, deadend.pt, coverage.npz}
  data/processed/<dataset>/pib_<split>.npy     (N, T, 25)
  data/processed/<dataset>/qdead_<split>.npy   (N, T, 25)
  data/processed/<dataset>/nhat_<split>.npy    (N, T)
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.algos.baselines import train_deadend  # noqa: E402
from rlsepsis.algos.q_learning import Transitions, q_values  # noqa: E402
from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.io import SPLITS, load_all, save_json, states  # noqa: E402
from rlsepsis.models.behavior import BehaviorModel, cross_fitted_proba  # noqa: E402
from rlsepsis.models.coverage import Coverage  # noqa: E402


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    dev = device()
    set_seed(0)
    data = load_all(cfg)
    Z = states(cfg, data, "Z")
    proc = path(cfg, "processed", ds)

    # ③ clinician model (MIMIC-IV) + cross-fitted external models
    print("  training clinician (behaviour) model ...", flush=True)
    bm = BehaviorModel(Z["train"].shape[-1], cfg, dev, seed=0)
    stats = bm.fit(Z["train"], data["train"], Z["val"], data["val"])
    torch.save(bm.state_dict(), path(cfg, "models", ds, "behavior.pt"))
    for s in ["train", "val", "test"]:
        np.save(proc / f"pib_{s}.npy", bm.proba(Z[s]))
    for s in ["eicu", "eicu_all"]:
        np.save(proc / f"pib_{s}.npy", cross_fitted_proba(Z[s], data[s], cfg, dev))

    # coverage n̂(s), leave-own-stay-out on the training split (see models/coverage.py)
    print("  fitting coverage model ...", flush=True)
    valid = data["train"]["valid"] > 0
    stay = np.broadcast_to(np.arange(valid.shape[0])[:, None], valid.shape)
    cov = Coverage(k=cfg["cql"]["knn_k"]).fit(Z["train"][valid], dev, groups=stay[valid])
    np.savez(path(cfg, "models", ds, "coverage.npz"), **cov.state_dict())
    for s in SPLITS:
        n = cov.counts(Z[s], dev, groups=stay if s == "train" else None) * (data[s]["valid"] > 0)
        np.save(proc / f"nhat_{s}.npy", n.astype(np.float32))
        v = data[s]["valid"] > 0
        print(f"    coverage {s:<9} median n̂ {np.median(n[v]):7.1f}   "
              f"share with n̂ < 5: {(n[v] < 5).mean():.3f}")

    # ④ dead-end network
    print("  training dead-end network ...", flush=True)
    tr = Transitions(Z["train"], data["train"], "r_terminal").to(dev)
    dead = train_deadend(tr, cfg, dev, seed=0)
    torch.save(dead.state_dict(), path(cfg, "models", ds, "deadend.pt"))
    for s in SPLITS:
        qd, _ = q_values(dead, Z[s], dev)
        np.save(proc / f"qdead_{s}.npy", qd.astype(np.float32))

    # sanity: dead-end risk of the clinician's action at the first step vs outcome
    from sklearn.metrics import roc_auc_score
    for s in ["test", "eicu"]:
        d = data[s]
        qd = np.load(proc / f"qdead_{s}.npy")
        risk = -np.take_along_axis(qd, d["a"][..., None], -1)[..., 0][:, 0]
        auc = roc_auc_score(d["died"], risk) if 0 < d["died"].mean() < 1 else float("nan")
        stats[f"deadend_auc_first_step_{s}"] = auc
        print(f"✓ dead-end risk at the first step predicts mortality: AUROC {auc:.3f} ({s})")
    save_json(stats, path(cfg, "results", ds, "support_models.json"))


if __name__ == "__main__":
    main()
