"""The single test run: every Role A model on test_common (2022), then RQ4's spatial folds.

    python Vivian_Role-A/07_freeze.py && python Vivian_Role-A/08_test.py

Each stage refuses to run unless the settings and prediction code match results/frozen.json.
A marker (results/test_run.json) records the run; a finished stage is not repeated.
"""
from __future__ import annotations

import subprocess
import sys
import time

from common import HERE, RESULTS, log, read_json, require_frozen, write_json

STAGES = [("baselines", ["01_baselines.py", "--test"]), ("linear", ["04_linear.py", "--test"]),
          ("lowrank", ["05_lowrank.py", "--test"]), ("boosted", ["06_n4_boosted.py", "--test"]),
          ("spatial", ["06_n4_boosted.py", "--spatial"])]

if __name__ == "__main__":
    require_frozen("test_common")
    marker = RESULTS / "test_run.json"
    done = read_json(marker) if marker.exists() else {}
    for name, cmd in STAGES:
        if name in done:
            log(f"{name}: already run at {done[name]['finished']}")
            continue
        t0 = time.time()
        subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]], check=True)
        done[name] = {"finished": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0)}
        write_json(marker, done)
        log(f"{name}: done in {time.time() - t0:.0f}s")
