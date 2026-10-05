"""
Run the RL sepsis-treatment pipeline in order.

  s02  Sepsis-3 cohorts + 4-h MDP steps (MIMIC-IV, eICU-CRD)
  s03  Exploratory data analysis
  s04  Feature engineering, actions, rewards, eICU quality filter
  s05  GRU encoder pre-training
  s06  Clinician model, dead-end network, data coverage
  s07  Train all policies (prior work, ablations, ours; 5 seeds in parallel)
  s12  High-confidence certification of Contribution D (Theorem 1) and certified frontier
  s08  Off-policy evaluation (Δ mortality vs clinicians), safety, subgroups
  s10  OVISS-style concordance analysis with E-values and falsification
  s11  Guideline-anchored counterfactual audits
  s09  TOPSIS + SMAA ranking, figures, REPORT.md, paper/ assets

Usage
  python run_pipeline.py              # resume after the last completed step
  python run_pipeline.py --from s05   # (re)start at a step
  python run_pipeline.py --check      # pre-flight checks only
  python run_pipeline.py --smoke      # crash test s03–s09 on a 10 % sample of the real cohort
                                      # (tiny budgets; all smoke outputs deleted afterwards)
"""

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rlsepsis.config import load_config, source_dir  # noqa: E402

STEPS = [
    ("s02", "s02_build_cohort.py", "Sepsis-3 cohorts and 4-hour MDP steps"),
    ("s03", "s03_eda.py", "Exploratory data analysis"),
    ("s04", "s04_preprocess.py", "Feature engineering, actions, rewards"),
    ("s05", "s05_pretrain_encoder.py", "GRU encoder pre-training"),
    ("s06", "s06_support_models.py", "Clinician model, dead-end network, coverage"),
    ("s07", "s07_train_policies.py", "Train all policies (5 seeds in parallel)"),
    ("s12", "s12_certify.py", "High-confidence certification of D (Theorem 1)"),
    ("s08", "s08_evaluate.py", "Off-policy evaluation, safety, subgroups"),
    ("s10", "s10_concordance.py", "Concordance analysis (OVISS-style)"),
    ("s11", "s11_audit.py", "Guideline-anchored counterfactual audits"),
    ("s09", "s09_report.py", "TOPSIS + SMAA, figures, report"),
]
IDS = [s for s, *_ in STEPS]
SMOKE_ARGS = {"s07": ["--steps", "300"], "s08": ["--fqe-steps", "300", "--boot", "30"]}

REQUIRED = {
    "mimic": ["hosp/patients.csv.gz", "hosp/admissions.csv.gz", "hosp/labevents.csv.gz",
              "hosp/microbiologyevents.csv.gz", "hosp/prescriptions.csv.gz",
              "hosp/diagnoses_icd.csv.gz", "icu/icustays.csv.gz", "icu/chartevents.csv.gz",
              "icu/inputevents.csv.gz", "icu/outputevents.csv.gz", "icu/procedureevents.csv.gz"],
    "eicu": ["patient.csv.gz", "vitalPeriodic.csv.gz", "vitalAperiodic.csv.gz", "lab.csv.gz",
             "infusionDrug.csv.gz", "intakeOutput.csv.gz", "medication.csv.gz",
             "microLab.csv.gz", "diagnosis.csv.gz", "nurseCharting.csv.gz",
             "respiratoryCare.csv.gz"],
}


class Log:
    def __init__(self, p):
        self.f = open(p, "a", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def keep_awake(on):
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def preflight(cfg, log):
    log("Pre-flight checks")
    log("=" * 60)
    ok = True
    log(f"Dataset     : {cfg['dataset']}")
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU, slow)"
        log(f"PyTorch     : {torch.__version__} | GPU: {gpu}")
    except ImportError:
        log("✗ PyTorch missing — reinstall requirements")
        ok = False
    for name, files in REQUIRED.items():
        src = source_dir(cfg, name)
        missing = [f for f in files
                   if not any(p.name.lower() == Path(f).name.lower()
                              for p in (src / Path(f).parent).glob("*.csv.gz"))]
        partial = list(src.rglob("*.part")) if src.exists() else []
        if missing or partial:
            ok = False
            log(f"✗ {name}: {len(missing)} tables missing, {len(partial)} still downloading in {src}")
            for f in missing[:6]:
                log(f"     missing {f}")
            log("  Run: .venv\\Scripts\\python.exe pipeline\\s01_download_data.py --full")
        else:
            gb = sum(p.stat().st_size for p in src.rglob("*.csv.gz")) / 1e9
            log(f"✓ {name:<5}: all tables present ({gb:.1f} GB) in {src}")
    free = shutil.disk_usage(ROOT).free / 1e9
    log(f"Free disk   : {free:.0f} GB")
    if free < 10:
        log("✗ less than 10 GB free")
        ok = False
    log("✓ Pre-flight passed" if ok else "✗ Pre-flight FAILED")
    return ok


def make_smoke_sample(log, frac=0.10, seed=0):
    import numpy as np
    import pandas as pd
    src, dst = ROOT / "data" / "interim" / "full", ROOT / "data" / "interim" / "smoke"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("mimic", "eicu"):
        w = pd.read_pickle(src / f"{name}_windows.pkl")
        stays = w["stay_id"].unique()
        keep = np.random.default_rng(seed).choice(stays, max(50, int(frac * len(stays))),
                                                  replace=False)
        w[w["stay_id"].isin(keep)].to_pickle(dst / f"{name}_windows.pkl")
        log(f"  smoke sample: {name} {len(keep):,} of {len(stays):,} stays")


def clean_smoke():
    for p in [ROOT / "data" / "interim" / "smoke", ROOT / "data" / "processed" / "smoke",
              ROOT / "results" / "smoke", ROOT / "figures" / "smoke", ROOT / "models" / "smoke",
              ROOT / "paper" / "smoke"]:
        shutil.rmtree(p, ignore_errors=True)


def run_step(sid, script, title, env, extra, log):
    log(f"\n[{datetime.now():%H:%M:%S}] ▶ {sid}  {title}")
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "pipeline" / script), *extra],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", cwd=ROOT, env=env)
    for line in proc.stdout:
        if "Warning" not in line:
            log("    " + line.rstrip())
    proc.wait()
    return proc.returncode, (time.time() - t0) / 60


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=IDS)
    ap.add_argument("--to", dest="end", choices=IDS, default=IDS[-1])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if args.smoke:
        env["RLSEPSIS_DATASET"] = "smoke"
        os.environ["RLSEPSIS_DATASET"] = "smoke"
    cfg = load_config()
    logs = ROOT / "results" / cfg["dataset"] / "pipeline_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = Log(logs / f"run_{datetime.now():%Y%m%d_%H%M%S}.log")

    if not preflight(cfg, log):
        sys.exit(1)
    if args.check:
        return

    if args.smoke:
        if not (ROOT / "data" / "interim" / "full" / "mimic_windows.pkl").exists():
            log("✗ smoke test needs the real cohort first: run_pipeline.py --to s02")
            sys.exit(1)
        clean_smoke()
        make_smoke_sample(log)
        t_all = time.time()
        for sid, script, title in STEPS[1:]:
            rc, mins = run_step(sid, script, title, env, SMOKE_ARGS.get(sid, []), log)
            if rc != 0:
                log(f"\n✗ SMOKE TEST FAILED at {sid} ({mins:.1f} min). Outputs kept in */smoke "
                    "for debugging.")
                sys.exit(1)
            log(f"✓ {sid} ok ({mins:.1f} min)")
        clean_smoke()
        log(f"\n✓ Smoke test passed in {(time.time() - t_all) / 60:.1f} min; smoke outputs deleted.")
        return

    progress_file = logs / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {"done": []}
    if args.start:
        start = args.start
        progress["done"] = [s for s in progress["done"] if IDS.index(s) < IDS.index(start)]
    else:
        pending = [s for s in IDS if s not in progress["done"]]
        if not pending:
            log("All steps already completed. Use --from s02 to run again.")
            return
        start = pending[0]
    steps = STEPS[IDS.index(start):IDS.index(args.end) + 1]

    log(f"\nRunning {steps[0][0]} → {steps[-1][0]}   started {datetime.now():%Y-%m-%d %H:%M}")
    keep_awake(True)
    t_all = time.time()
    try:
        for sid, script, title in steps:
            rc, mins = run_step(sid, script, title, env, [], log)
            if rc != 0:
                log(f"\n✗ {sid} FAILED after {mins:.1f} min. Fix the error above, then run "
                    f"START_PIPELINE.bat again — it resumes from {sid}.")
                sys.exit(1)
            progress["done"].append(sid)
            progress_file.write_text(json.dumps(progress, indent=2))
            log(f"✓ {sid} done in {mins:.1f} min")
    finally:
        keep_awake(False)

    log(f"\n✓ Pipeline finished in {(time.time() - t_all) / 3600:.2f} h")
    log(f"  Report : results\\{cfg['dataset']}\\REPORT.md")
    log(f"  Paper  : paper\\{cfg['dataset']}\\")


if __name__ == "__main__":
    main()
