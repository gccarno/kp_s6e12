#!/usr/bin/env python
"""Snapshot submission-slot use for the dashboard: slots used and left per UTC day, and what
tonight's scheduler would submit.

    python scripts/subs_snapshot.py

  per day        every submission in the Kaggle submissions table (the record), counted by its
                 UTC date, from the contest's first day to today. Errored submissions count too,
                 because Kaggle counts them against the limit.
  tonight        the run order printed by `submit_scheduler.py list` on oci-free, which is what the
                 23:15 UTC cron would submit (the VM's runs.csv is the scheduler's truth). If ssh
                 fails, the same pick() runs on the laptop's runs.csv and is marked as an estimate.
Writes reports/subs_latest.json. Run it in the dashboard ritual, before dashboard.py.
"""
import json, re, subprocess, sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from config import DAILY_LIMIT, DEADLINE_UTC, VM_REPO  # noqa: E402
import kaggle_io  # noqa: E402

OUT = ROOT / "reports" / "subs_latest.json"
FIRST_DAY = datetime(2026, 12, 1, tzinfo=timezone.utc)
PICK = re.compile(r"^\s*\d+\.\s+([0-9a-f]{8})\s+(\S+)\s+OOF\s+(\S+)\s+(queue|auto)\s+(.*)$")


def tonight_vm():
    cmd = f"cd {VM_REPO} && .venv/bin/python scripts/submit_scheduler.py list"
    p = subprocess.run(["ssh", "-o", "ConnectTimeout=15", "oci-free", cmd],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0 or "slots free today" not in p.stdout:
        raise RuntimeError(p.stderr.strip()[-300:] or "no scheduler output")
    picks = []
    for line in p.stdout.splitlines():
        m = PICK.match(line)
        if m:
            picks.append({"run_id": m[1], "tag": m[2], "oof": float(m[3]), "src": m[4],
                          "description": m[5].strip()})
    return picks


def tonight_local():
    import runlog
    from submit_scheduler import already_done, autofill_on, pick, read_queue
    rows = runlog.read_rows()
    by_id = {r["run_id"]: r for r in rows}
    q = read_queue()
    out = []
    for rid in pick(q, rows, already_done(), DAILY_LIMIT, autofill=autofill_on()):
        r = by_id[rid]
        out.append({"run_id": rid, "tag": r.get("run_tag", ""), "oof": float(r.get("final_oof_auc") or 0),
                    "src": "queue" if rid in q else "auto", "description": r.get("description", "")[:60]})
    return out


def main():
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    subs = kaggle_io.submissions_table()
    per_day = Counter(str(s.get("date", ""))[:10] for s in subs)
    days, d = [], FIRST_DAY
    while d.strftime("%Y-%m-%d") <= today:
        k = d.strftime("%Y-%m-%d")
        days.append({"date": k, "used": per_day.get(k, 0), "left": max(0, DAILY_LIMIT - per_day.get(k, 0))})
        d += timedelta(days=1)
    used_today = per_day.get(today, 0)
    deadline = datetime.fromisoformat(DEADLINE_UTC)
    days_after = max(0, (deadline.date() - now.date()).days)       # full days after today
    try:
        picks, source = tonight_vm(), "oci-free scheduler"
    except Exception as e:  # noqa: BLE001
        print(f"ssh to oci-free failed ({e}); estimating tonight from the laptop's runs.csv")
        picks, source = tonight_local(), "laptop estimate"
    left_today = max(0, DAILY_LIMIT - used_today)
    snap = {"snapshot_utc": now.strftime("%Y-%m-%d %H:%M"), "daily_limit": DAILY_LIMIT,
            "today": today, "used_today": used_today, "left_today": left_today,
            "days": days, "total_used": sum(x["used"] for x in days),
            "total_unused": sum(x["left"] for x in days if x["date"] < today),
            "left_overall": left_today + DAILY_LIMIT * days_after,
            "tonight": picks[:left_today], "banked_beyond": picks[left_today:],
            "tonight_source": source}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(snap, indent=1))
    n = len(snap["tonight"])
    print(f"today {today}: {used_today}/{DAILY_LIMIT} used, {left_today} left; tonight's scheduler fills {n}"
          f" ({source}): {' '.join(p['tag'] for p in snap['tonight'])}"
          + (f"  ** {left_today - n} slot(s) would go idle **" if n < left_today else ""))
    print(f"contest: {snap['total_used']} used, {snap['total_unused']} slot(s) left idle on past days, "
          f"{snap['left_overall']} still available")


if __name__ == "__main__":
    main()
