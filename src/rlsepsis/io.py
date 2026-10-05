"""Loading / saving processed data and model artefacts."""

import json

import numpy as np

from .config import path

SPLITS = ["train", "val", "test", "eicu", "eicu_all"]


def load_split(cfg, split):
    d = np.load(path(cfg, "processed", cfg["dataset"], f"{split}.npz"))
    return {k: d[k] for k in d.files}


def load_all(cfg):
    return {s: load_split(cfg, s) for s in SPLITS}


def load_Z(cfg, split):
    return np.load(path(cfg, "processed", cfg["dataset"], f"Z_{split}.npy"))


def states(cfg, data, kind):
    """
    kind 'X'   snapshot features (47)             — replication-spec baselines
    kind 'Z'   frozen GRU history embedding (64)  — proposed method and modern baselines
    kind 'ZX'  both                               — FQE / evaluation models
    """
    out = {}
    for s in data:
        if kind == "X":
            out[s] = data[s]["X"]
        elif kind == "Z":
            out[s] = load_Z(cfg, s)
        elif kind == "ZX":
            out[s] = np.concatenate([load_Z(cfg, s), data[s]["X"]], axis=-1)
    return out


def save_json(obj, p):
    p.write_text(json.dumps(obj, indent=2, default=float))
