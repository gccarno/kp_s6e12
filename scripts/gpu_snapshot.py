#!/usr/bin/env python
"""Estimate this week's Kaggle GPU use, for the dashboard.

    python scripts/gpu_snapshot.py

Kaggle's API doesn't expose the quota, so the hours are rebuilt from our own kernels:
  collected GPU runs     notebook_runtime_sec from runs.csv (learner in GPU_LEARNERS, a real kernel_ref)
  in-flight GPU kernels  now - lastRunTime for every s6e12 kernel with enable_gpu that is RUNNING
Each run counts toward the week it started in (weeks start GPU_RESET_WEEKDAY 00:00 UTC).
Kaggle's meter also bills session start-up, so its number runs a little higher. Readings copied
from kaggle.com/settings go in experiments/gpu_quota.csv and are shown next to the estimate.
Writes reports/gpu_latest.json. Run it in the dashboard ritual, before dashboard.py.
"""
import csv, io, json, re, subprocess, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from config import GPU_LEARNERS, GPU_RESET_WEEKDAY, GPU_WEEKLY_HOURS, SHORT  # noqa: E402
from kaggle_io import _kaggle_exe  # noqa: E402

OUT = ROOT / "reports" / "gpu_latest.json"


def week_start(t):
    d = (t.weekday() - GPU_RESET_WEEKDAY) % 7
    return (t - timedelta(days=d)).replace(hour=0, minute=0, second=0, microsecond=0)


def kaggle(*a):
    return subprocess.run([_kaggle_exe(), *a], capture_output=True, text=True).stdout


def in_flight(now, since):
    """GPU kernels started since `since` that are still RUNNING or QUEUED."""
    text = kaggle("kernels", "list", "--mine", "--csv", "--page-size", "100", "--sort-by", "dateRun")
    text = text[text.find("ref,"):]          # skip any CLI warning printed before the header
    rows = list(csv.DictReader(io.StringIO(text)))
    out = []
    tmp = Path(tempfile.mkdtemp(prefix="km_"))
    for r in rows:
        if f"/{SHORT}-" not in r.get("ref", ""):
            continue
        start = datetime.fromisoformat(r["lastRunTime"]).replace(tzinfo=timezone.utc)
        if start < since:
            continue
        st = kaggle("kernels", "status", r["ref"])
        m = re.search(r"Status\.([A-Z_]+)", st)
        status = m.group(1) if m else ""
        if status not in ("RUNNING", "QUEUED"):
            continue
        d = tmp / r["ref"].split("/")[1]
        kaggle("kernels", "pull", r["ref"], "-p", str(d), "-m")
        meta = json.loads((d / "kernel-metadata.json").read_text())
        if not meta.get("enable_gpu"):
            continue
        h = (now - start).total_seconds() / 3600 if status == "RUNNING" else 0.0
        out.append({"kernel": r["ref"].split("/")[1], "status": status,
                    "started_utc": start.strftime("%Y-%m-%d %H:%M"), "hours": round(h, 2)})
    return out


def main():
    now = datetime.now(timezone.utc)
    ws = week_start(now)
    runs = pd.read_csv(ROOT / "experiments" / "runs.csv")
    g = runs[runs.learner.isin(GPU_LEARNERS) & runs.kernel_ref.fillna("").str.contains("/")
             & runs.notebook_runtime_sec.notna()].copy()
    g["end"] = pd.to_datetime(g.timestamp_utc, utc=True)
    g["start"] = g.end - pd.to_timedelta(g.notebook_runtime_sec, unit="s")
    g["week"] = g.start.map(lambda t: week_start(t.to_pydatetime()).strftime("%Y-%m-%d"))
    g["hours"] = g.notebook_runtime_sec / 3600
    flying = in_flight(now, ws)
    collected = set(g.kernel_ref.str.split("/").str[1])
    flying = [f for f in flying if f["kernel"] not in collected or f["status"] == "RUNNING"]
    weeks = g.groupby("week").hours.sum().round(2).to_dict()
    cur = ws.strftime("%Y-%m-%d")
    weeks[cur] = round(weeks.get(cur, 0.0) + sum(f["hours"] for f in flying), 2)
    readings = []
    qf = ROOT / "experiments" / "gpu_quota.csv"
    if qf.exists():
        readings = pd.read_csv(qf).to_dict("records")
    snap = {"snapshot_utc": now.strftime("%Y-%m-%d %H:%M"), "week_start": cur,
            "next_reset": (ws + timedelta(days=7)).strftime("%Y-%m-%d"), "quota_hours": GPU_WEEKLY_HOURS,
            "used_hours": weeks[cur], "in_flight": flying,
            "weeks": [{"week": k, "hours": v} for k, v in sorted(weeks.items())],
            "this_week_runs": g[g.week == cur][["run_tag", "hours"]].round(2).to_dict("records"),
            "readings": readings}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(snap, indent=1))
    left = GPU_WEEKLY_HOURS - snap["used_hours"]
    print(f"GPU week from {cur}: ~{snap['used_hours']:.1f} / {GPU_WEEKLY_HOURS} h used, ~{left:.1f} h left; "
          f"resets {snap['next_reset']} 00:00 UTC")
    for f in flying:
        print(f"  in flight: {f['kernel']} {f['status']} since {f['started_utc']} ({f['hours']:.2f} h)")


if __name__ == "__main__":
    main()
