"""
Step 02 — Sepsis-3 cohorts and 4-hour MDP steps (blueprint Sect. 3, 4.1).

MIMIC-IV -> development cohort, eICU-CRD -> external validation cohort.
Output: data/interim/<dataset>/{mimic,eicu}_windows.pkl
        results/<dataset>/cohort_summary.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.config import load_config, path, source_dir  # noqa: E402
from rlsepsis.data import eicu, mimic  # noqa: E402
from rlsepsis.data.windows import build_windows  # noqa: E402


def main():
    cfg = load_config()
    out_dir = path(cfg, "interim", cfg["dataset"])
    rows = []

    for name, module in [("mimic", mimic), ("eicu", eicu)]:
        src = source_dir(cfg, name)
        if not src.exists() or not any(src.rglob("*.csv.gz")):
            raise FileNotFoundError(f"{src} is empty — run pipeline/s01_download_data.py first")

        started = time.time()
        print(f"\n[{name}] extracting from {src}", flush=True)
        tables = module.extract(src, cfg)
        windows = build_windows(tables, cfg)
        windows.to_pickle(out_dir / f"{name}_windows.pkl")

        per = windows.groupby("stay_id").agg(T=("t", "size"), died=("died", "first"))
        rows.append({
            "source": name,
            "candidate stays (suspected infection)": len(tables["stays"]),
            "Sepsis-3 cohort (stays)": len(per),
            "patients": windows["patient_id"].nunique(),
            "4-h steps": len(windows),
            "mean steps / stay": round(per["T"].mean(), 1),
            "mortality": round(per["died"].mean(), 3),
            "minutes": round((time.time() - started) / 60, 1),
        })
        print(f"[{name}] {rows[-1]}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(path(cfg, "results", cfg["dataset"], "cohort_summary.csv"), index=False)
    print("\n" + summary.to_string(index=False))


if __name__ == "__main__":
    main()
