"""
Step 01 — Download the data from PhysioNet.

Demo (default, no login needed):
    MIMIC-IV Clinical Database Demo v2.2   -> data/raw/mimic-iv-demo/
    eICU-CRD Demo v2.0.1                   -> data/raw/eicu-crd-demo/

Full (credentialed; you must have signed both data use agreements):
    .venv\\Scripts\\python.exe pipeline\\s01_download_data.py --full
    MIMIC-IV v3.1                          -> data/raw/mimic-iv/
    eICU-CRD v2.0                          -> data/raw/eicu-crd/
  Run this yourself in a terminal: it asks for your PhysioNet username and
  password. The password is used only for this download and is not stored.
  Large files are fetched as 8 parallel byte ranges (much faster on PhysioNet).
  Then set `dataset: full` in configs/default.yaml.

Only the tables the pipeline uses are downloaded. Interrupted downloads
resume from where they stopped.
"""

import argparse
import getpass
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlsepsis.config import PROJECT_ROOT, load_config  # noqa: E402

MIMIC_TABLES = [
    "hosp/patients.csv.gz", "hosp/admissions.csv.gz", "hosp/labevents.csv.gz",
    "hosp/d_labitems.csv.gz", "hosp/microbiologyevents.csv.gz", "hosp/prescriptions.csv.gz",
    "hosp/diagnoses_icd.csv.gz", "hosp/omr.csv.gz",
    "icu/icustays.csv.gz", "icu/chartevents.csv.gz", "icu/d_items.csv.gz",
    "icu/inputevents.csv.gz", "icu/outputevents.csv.gz", "icu/procedureevents.csv.gz",
]
EICU_TABLES = [
    "patient.csv.gz", "hospital.csv.gz", "vitalPeriodic.csv.gz", "vitalAperiodic.csv.gz",
    "lab.csv.gz", "infusionDrug.csv.gz", "intakeOutput.csv.gz", "medication.csv.gz",
    "microLab.csv.gz", "diagnosis.csv.gz", "nurseCharting.csv.gz", "respiratoryCare.csv.gz",
    "apachePatientResult.csv.gz", "apacheApsVar.csv.gz", "pastHistory.csv.gz",
]

SOURCES = {
    "demo": {
        "mimic-iv-demo": ("https://physionet.org/files/mimic-iv-demo/2.2/", MIMIC_TABLES),
        "eicu-crd-demo": ("https://physionet.org/files/eicu-crd-demo/2.0.1/",
                          [t.replace("infusionDrug", "infusiondrug") for t in EICU_TABLES]),
    },
    "full": {
        "mimic-iv": ("https://physionet.org/files/mimiciv/3.1/", MIMIC_TABLES),
        "eicu-crd": ("https://physionet.org/files/eicu-crd/2.0/", EICU_TABLES),
    },
}


SEGMENTS = 8                                   # parallel byte ranges per large file
SEGMENT_MIN_BYTES = int(float(os.environ.get("RLSEPSIS_SEGMENT_MIN_MB", 64)) * 1e6)
RETRIES = 50                                   # ~45 min of tolerance for network outages


def _check(r, url):
    if r.status_code in (401, 403):
        raise PermissionError(
            f"{r.status_code} for {url} — check your credentials and that you "
            f"signed this dataset's data use agreement.")


def _backoff(attempt):
    time.sleep(min(60, 2 ** attempt))


def _stream_range(session, url, path, start, end):
    """Append bytes [start + already, end] of url to path, retrying until complete."""
    for attempt in range(RETRIES):
        have = path.stat().st_size if path.exists() else 0
        if end is not None and start + have > end:
            return
        rng = f"bytes={start + have}-" + ("" if end is None else str(end))
        try:
            with session.get(url, stream=True, timeout=120, headers={"Range": rng}) as r:
                _check(r, url)
                if r.status_code == 200 and start + have > 0:
                    raise RuntimeError("server ignored the Range header")
                r.raise_for_status()
                with open(path, "ab") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            if end is None:
                return
        except PermissionError:
            raise
        except Exception:
            if attempt == RETRIES - 1:
                raise
            _backoff(attempt)


def fetch(session, url, dest):
    """
    Download one file, resuming any partial download.
    Files larger than SEGMENT_MIN_BYTES are fetched as SEGMENTS parallel byte ranges
    (PhysioNet limits the speed of each connection), then joined and size-checked.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"

    head = session.head(url, allow_redirects=True, timeout=60)
    _check(head, url)
    size = int(head.headers.get("Content-Length", 0)) or None
    done = part.stat().st_size if part.exists() else 0

    if size is None or size - done < SEGMENT_MIN_BYTES:
        _stream_range(session, url, part, 0, None)
    else:
        # fixed segment layout, saved so a restart continues the same segments
        manifest = dest.with_suffix(dest.suffix + ".segments.json")
        if manifest.exists():
            bounds = json.loads(manifest.read_text())
        else:
            edges = np.linspace(done, size, SEGMENTS + 1).astype(int)
            bounds = [[int(a), int(b) - 1] for a, b in zip(edges[:-1], edges[1:])]
            manifest.write_text(json.dumps(bounds))
        segs = [dest.with_suffix(dest.suffix + f".seg{k}") for k in range(len(bounds))]
        with ThreadPoolExecutor(max_workers=len(bounds)) as ex:
            list(ex.map(lambda k: _stream_range(session, url, segs[k], *bounds[k]),
                        range(len(bounds))))
        for seg, (a, b) in zip(segs, bounds):
            if seg.stat().st_size != b - a + 1:
                raise RuntimeError(f"segment {seg.name} incomplete — run again to resume")
        with open(part, "ab") as out:
            for seg in segs:
                with open(seg, "rb") as f:
                    while chunk := f.read(1 << 24):
                        out.write(chunk)
        for seg in segs:
            seg.unlink()
        manifest.unlink()

    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"size mismatch ({part.stat().st_size} != {size}) — run again")
    part.replace(dest)
    return f"{dest.stat().st_size / 1e6:,.1f} MB"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="download credentialed MIMIC-IV v3.1 + eICU-CRD v2.0")
    args = parser.parse_args()

    cfg = load_config()
    raw = PROJECT_ROOT / cfg["paths"]["raw"]
    mode = "full" if args.full else "demo"

    session = requests.Session()
    # Identify as wget (PhysioNet's documented download client)
    session.headers["User-Agent"] = "Wget/1.21.4"
    if args.full:
        print("PhysioNet login (used only for this download, not stored)")
        session.auth = (input("  Username: ").strip(), getpass.getpass("  Password: "))

    jobs = [(name, rel, base + rel, raw / name / rel)
            for name, (base, tables) in SOURCES[mode].items() for rel in tables]

    print(f"\nDownloading {len(jobs)} tables ({mode}) into {raw}")
    print("Large files (chartevents, labevents) take a while.\n")

    with ThreadPoolExecutor(max_workers=3) as ex:
        futures = {ex.submit(fetch, session, url, dest): (name, rel)
                   for name, rel, url, dest in jobs}
        failed = []
        for fut, (name, rel) in futures.items():
            try:
                print(f"  ✓ {name:<15} {rel:<35} {fut.result()}", flush=True)
            except Exception as exc:
                failed.append(rel)
                print(f"  ✗ {name:<15} {rel:<35} {exc}", flush=True)

    if failed:
        print(f"\n✗ {len(failed)} tables failed — run the same command again to resume.")
        sys.exit(1)

    print(f"\n✓ All {len(jobs)} tables downloaded.")
    if args.full:
        print("Next: set `dataset: full` in configs/default.yaml, then run START_PIPELINE.bat")


if __name__ == "__main__":
    main()
