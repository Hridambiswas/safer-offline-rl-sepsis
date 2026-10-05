"""
Step 05 — Pre-train the GRU history encoder (blueprint Sect. 9.3 ①, Eq. 16), freeze it,
and encode every split.

Outputs
  models/<dataset>/encoder.pt
  data/processed/<dataset>/Z_{train,val,test,eicu}.npy     (N, T, 64)
  results/<dataset>/encoder/history.csv
  figures/<dataset>/encoder/training_curve.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.config import device, load_config, path, set_seed  # noqa: E402
from rlsepsis.io import SPLITS, load_all  # noqa: E402
from rlsepsis.models.encoder import encode, pretrain  # noqa: E402


def main():
    cfg = load_config()
    ds = cfg["dataset"]
    dev = device()
    set_seed(0)
    data = load_all(cfg)

    print(f"  pre-training GRU encoder on {len(data['train']['length']):,} training stays "
          f"({dev}) ...", flush=True)
    model, history = pretrain(data["train"], data["val"], cfg, dev, seed=0)
    torch.save(model.state_dict(), path(cfg, "models", ds, "encoder.pt"))

    for s in SPLITS:
        Z = encode(model, data[s], dev)
        np.save(path(cfg, "processed", ds, f"Z_{s}.npy"), Z)
        print(f"  encoded {s:<5} -> {Z.shape}")

    h = pd.DataFrame(history)
    h.to_csv(path(cfg, "results", ds, "encoder", "history.csv"), index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, col, title in [(axes[0], "val_recon", "Next-observation MSE"),
                           (axes[1], "val_bce", "Mortality BCE"),
                           (axes[2], "val_sofa_corr", "corr(g(z), SOFA)")]:
        ax.plot(h["epoch"], h[col], "o-", ms=3)
        ax.set_title(title)
        ax.set_xlabel("epoch")
    plt.tight_layout()
    plt.savefig(path(cfg, "figures", ds, "encoder", "training_curve.png"), dpi=200)
    plt.close()
    print(f"✓ encoder: best epoch {int(h['val_loss'].idxmin()) + 1}, "
          f"val SOFA corr {h.loc[h['val_loss'].idxmin(), 'val_sofa_corr']:.3f}")


if __name__ == "__main__":
    main()
