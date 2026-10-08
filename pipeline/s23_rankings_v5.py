"""
Step 23 — Multi-criteria ranking (TOPSIS) and its robustness to the weights (SMAA) on the manuscript's tables,
i.e. off-policy evaluation with the corrected clinician model (s21–s22). Same functions, criteria, weights and
method groups as the report step s09 (which ranked runs 1–3 with the original clinician model).

Outputs: results/<ds>/evaluation_v5_combined/{topsis,smaa}_<split>.csv

    python pipeline/s23_rankings_v5.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rlsepsis.config import load_config, path  # noqa: E402
from rlsepsis.eval.safety import smaa, topsis  # noqa: E402
from s09_report import MAIN_GROUPS, SPLITS  # noqa: E402


def main():
    cfg = load_config()
    ev = path(cfg, "results", cfg["dataset"], "evaluation_v5_combined")
    crit = cfg["topsis"]["criteria"]
    equal = {k: [1.0, v[1]] for k, v in crit.items()}
    no_ess = {k: v for k, v in crit.items() if k != "ESS"}
    for split in SPLITS:
        p = ev / f"summary_{split}.csv"
        if not p.exists():
            continue
        s_all = pd.read_csv(p).set_index("label")
        s = s_all[s_all["group"].isin(MAIN_GROUPS)]
        t = topsis(s, crit)
        t.insert(0, "group", s["group"].reindex(t.index))
        t.insert(0, "method", s["method"].reindex(t.index))
        t["Rank_equal_weights"] = topsis(s, equal)["Rank"].reindex(t.index)
        t["Rank_without_ESS"] = topsis(s, no_ess)["Rank"].reindex(t.index)
        t.to_csv(ev / f"topsis_{split}.csv")
        sm = smaa(s, crit, n=cfg["topsis"]["smaa_samples"])
        sm.insert(0, "method", s["method"].reindex(sm.index))
        sm.to_csv(ev / f"smaa_{split}.csv")
        top = t.sort_values("Rank").head(3)
        print(f"{split}: top 3 by TOPSIS: " + ", ".join(f"{i} ({r.TOPSIS_score:.3f})" for i, r in top.iterrows()))


if __name__ == "__main__":
    main()
