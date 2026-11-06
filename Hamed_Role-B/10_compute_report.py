"""Compute report for Role B (universal settings: parameter count, training time, hardware).

    python Hamed_Role-B/10_compute_report.py

Reads the HTCondor job logs (results/logs/condor_*.log: host, CPUs, wall and CPU time, peak
memory) and the three stages that ran on a laptop before the move to ISyE, plus model sizes
from the selected configurations. Writes results/compute_report.csv and results/COMPUTE.md.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from common import RESULTS, read_json

LOGS = RESULTS / "logs"
STAGES = {
    "tests": "shared-package tests", "02_rf_val": "random forest, validation",
    "03_fit_diagnostics": "fit diagnostics", "05_rq4_folds": "RQ4 fold models",
    "06_cold_lgbm": "N2 G-methods, validation", "07_cold_tabicl": "N2 TabICL, validation",
    "t_freeze": "test: freeze", "t_lgbm": "test: LightGBM", "t_rf": "test: random forest",
    "t_grq4": "test: RQ4", "t_gn2": "test: N2 G-methods", "t_t3s0": "test: TabICL seed 0",
    "t_t3s1": "test: TabICL seed 1", "t_t3s2": "test: TabICL seed 2",
    "t_t4f0": "test: N2 TabICL fold 0", "t_t4f1": "test: N2 TabICL fold 1",
    "t_t4f2": "test: N2 TabICL fold 2", "t_t4f3": "test: N2 TabICL fold 3",
    "t_t4f4": "test: N2 TabICL fold 4", "t_t4asm": "test: N2 assemble",
    "x_xgb": "explore: XGBoost", "x_cat": "explore: CatBoost", "x_qlgbm": "explore: quantile LightGBM",
    "x_ngb": "explore: NGBoost", "x_analysis": "explore: analysis",
}
TS = re.compile(r"^(\d{3}) \(\S+\) (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (.*)$")


def parse(path: Path) -> dict | None:
    """The last execution that ended with exit code 0."""
    lines = path.read_text().splitlines()
    start = host = None
    out = None
    for i, line in enumerate(lines):
        m = TS.match(line)
        if not m:
            continue
        code, when, text = m.groups()
        when = datetime.strptime(when, "%Y-%m-%d %H:%M:%S")
        if code == "001":
            start, host = when, (re.search(r"alias=([\w.-]+)", text) or [None, "?"])[1]
        if code == "005" and start is not None:
            block = "\n".join(lines[i: i + 25])
            if "exit-code 0" not in block:
                continue
            usr = re.search(r"Usr (\d+) (\d+):(\d+):(\d+), Sys (\d+) (\d+):(\d+):(\d+)\s+-\s+Run Remote", block)
            cpu_s = 0
            if usr:
                d1, h1, m1, s1, d2, h2, m2, s2 = map(int, usr.groups())
                cpu_s = (d1 * 86400 + h1 * 3600 + m1 * 60 + s1) + (d2 * 86400 + h2 * 3600 + m2 * 60 + s2)
            cpus = re.search(r"Cpus\s+:\s+\S*\s+(\d+)", block)
            mem = re.search(r"Memory \(MB\)\s+:\s+(\d+)\s+(\d+)", block)
            wall = round((when - start).total_seconds() / 60, 1)
            recorded = cpu_s > 0 or wall < 1          # reconnected jobs report zero usage
            out = {"host": host.split(".")[0], "cpus": int(cpus.group(1)) if cpus else None,
                   "wall_min": wall,
                   "cpu_hours": round(cpu_s / 3600, 2) if recorded else None,
                   "peak_memory_gb": (round(int(mem.group(1)) / 1024, 1)
                                      if mem and (recorded and int(mem.group(1)) > 0) else None)}
    return out


def stamped_stage(name: str, log: str, host: str, cpus: int, start: str | None = None) -> dict | None:
    """Wall time from the [HH:MM:SS] stamps of a log (laptop and castle runs). start: the
    launch time when the first stamp comes only after the first fit."""
    p = LOGS / log
    if not p.exists():
        return None
    stamps = re.findall(r"^\[(\d{2}:\d{2}:\d{2})\]", p.read_text(), flags=re.M)
    if len(stamps) < 1 + (start is None):
        return None
    t0 = datetime.strptime(start or stamps[0], "%H:%M:%S")
    t1 = datetime.strptime(stamps[-1], "%H:%M:%S")
    return {"stage": name, "host": host, "cpus": cpus,
            "wall_min": round((t1 - t0).total_seconds() / 60, 1), "cpu_hours": None,
            "peak_memory_gb": None}


LAPTOP, CASTLE = "laptop (Apple, 10 cores, 16 GB)", "isye-castle (24 cores, 62 GB)"


def main():
    rows = []
    for name, log, host, cpus, start in (
            ("LightGBM tuning + seeds, validation", "01_lgbm_val.log", LAPTOP, 6, None),
            ("LightGBM horizons, validation", "01b_lgbm_horizons.log", LAPTOP, 6, None),
            ("TabICL settings + own vs nearest, validation", "04_tfm_val.log", LAPTOP, 1, None),
            ("test analysis (08c)", "castle_analysis.log", CASTLE, 8, None),
            ("explore: XGBoost", "castle_x_xgb.log", CASTLE, 8, "16:24:30"),
            ("explore: CatBoost", "castle_x_cat.log", CASTLE, 8, "16:37:30"),      # after XGBoost
            ("explore: quantile LightGBM", "castle_x_qlgbm.log", CASTLE, 8, "16:24:30"),
            ("explore: NGBoost", "castle_x_ngb.log", CASTLE, 2, "16:30:51"),      # after qLGBM
            ("explore: analysis", "castle_x_analysis.log", CASTLE, 4, "18:09:00")):  # after NGBoost
        r = stamped_stage(name, log, host, cpus, start)
        if r:
            rows.append(r)
    for key, label in STAGES.items():
        p = LOGS / f"condor_{key}.log"
        if p.exists():
            r = parse(p)
            if r:
                rows.append({"stage": label, **r})
    jobs = pd.DataFrame(rows)
    jobs.to_csv(RESULTS / "compute_report.csv", index=False)

    lg = read_json(RESULTS / "lgbm_selected.json")
    rf = read_json(RESULTS / "rf_selected.json")
    sizes = []
    for v, tasks in lg.items():
        for task, c in tasks.items():
            sizes.append({"model": "LightGBM", "variant": v, "head": task,
                          "size": f"{c['best_iter']} trees × ≤ {c['config']['num_leaves']} leaves "
                                  f"(≤ {c['best_iter'] * c['config']['num_leaves']:,} leaf values)"})
    for v, tasks in rf.items():
        for task, c in tasks.items():
            leaf = c["config"]["min_samples_leaf"]
            sizes.append({"model": "random forest", "variant": v, "head": task,
                          "size": f"200 trees, max_features {c['config']['max_features']}, "
                                  f"min_samples_leaf {leaf} (≤ {200 * 202_000 // leaf:,} leaves)"})
    sizes += [{"model": "TabICL", "variant": "own / nearest", "head": "occ",
               "size": "27.6 M parameters, pretrained and frozen; context 4 000 rows"},
              {"model": "TabICL", "variant": "own / nearest", "head": "amount",
               "size": "28.5 M parameters, pretrained and frozen; context 4 000 rows"}]
    sz = pd.DataFrame(sizes)
    total_cpu = jobs["cpu_hours"].sum(skipna=True)
    md = ["# Role B — compute report", "",
          "Universal settings: parameter count, training time, hardware. HTCondor jobs ran on the "
          "ISyE pool (Linux x86-64 execution nodes; wall time from start to end of the final, "
          "successful execution); the first three stages ran on a laptop before the move.", "",
          f"Recorded CPU time on ISyE: **at least {total_cpu:.1f} CPU-hours** (jobs that were "
          "disconnected and reconnected by HTCondor report no usage; those cells are empty).", "",
          "## Jobs", "", jobs.to_markdown(index=False), "", "## Model sizes (6 h)", "",
          sz.to_markdown(index=False), ""]
    (RESULTS / "COMPUTE.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
