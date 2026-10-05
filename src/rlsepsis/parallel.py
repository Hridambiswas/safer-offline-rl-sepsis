"""Run one worker process per seed in parallel and stream their output."""

import os
import subprocess
import sys
import threading


def run_workers(script, seeds, extra_args=()):
    """
    Launch `python script --worker --seeds <s> <extra_args>` for every seed at once.
    The small networks leave the GPU mostly idle, so parallel seeds give a near-linear
    speed-up. Returns True if every worker succeeded.
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    procs = {}
    for s in seeds:
        procs[s] = subprocess.Popen(
            [sys.executable, "-u", str(script), "--worker", "--seeds", str(s), *extra_args],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", env=env)

    lock = threading.Lock()

    def pump(seed, proc):
        for line in proc.stdout:
            if "Warning" in line or not line.strip():
                continue
            with lock:
                print(f"[seed {seed}] {line.rstrip()}", flush=True)

    threads = [threading.Thread(target=pump, args=(s, p), daemon=True) for s, p in procs.items()]
    for t in threads:
        t.start()
    codes = {s: p.wait() for s, p in procs.items()}
    for t in threads:
        t.join()
    failed = [s for s, c in codes.items() if c != 0]
    if failed:
        print(f"✗ workers for seeds {failed} failed", flush=True)
    return not failed
