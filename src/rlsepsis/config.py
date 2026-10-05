"""Configuration and shared paths."""

import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = Path(os.environ.get("RLSEPSIS_CONFIG", PROJECT_ROOT / "configs" / "default.yaml"))


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # RLSEPSIS_DATASET=smoke runs a crash test without editing the config
    cfg["dataset"] = os.environ.get("RLSEPSIS_DATASET", cfg["dataset"])
    if cfg["dataset"] == "smoke":
        # crash test on a small sample of the real cohort: relax size thresholds, 2 seeds
        cfg["eicu_quality"]["min_stays"] = 2
        cfg["seeds"] = [0, 1]
        cfg["encoder"]["max_epochs"] = 3
        cfg["behavior"]["max_epochs"] = 3
        cfg["deadend"]["train_steps"] = 200
        cfg["topsis"]["smaa_samples"] = 200
    return cfg


def path(cfg, key, *parts):
    """Absolute project path for cfg['paths'][key] / parts, created if missing."""
    p = PROJECT_ROOT / cfg["paths"][key]
    p = p.joinpath(*parts) if parts else p
    target = p if not p.suffix else p.parent
    target.mkdir(parents=True, exist_ok=True)
    return p


def source_dir(cfg, which):
    """Raw-data directory for 'mimic' or 'eicu' for the configured dataset."""
    return PROJECT_ROOT / cfg["paths"]["raw"] / cfg["sources"][cfg["dataset"]][which]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
