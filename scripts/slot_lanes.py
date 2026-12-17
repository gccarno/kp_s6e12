#!/usr/bin/env python
"""Submission lanes for the dashboard: 5 slots a day over a 5-day UTC window (2 days back,
today, 2 days ahead), each slot carrying a model card.

    python scripts/slot_lanes.py                 # writes logs/slot_lanes.json (run ON the VM)
    python scripts/slot_lanes.py --out FILE

Runs on oci-free by cron (hourly at :20, plus 23:35 after the scheduler); the laptop's
scripts/checkin.py copies the file to reports/slot_lanes.json for dashboard.py.

  past days + today's used slots   the Kaggle submissions table (the record), matched to runs by
                                   the "[run_id]" message prefix; errored submissions count,
                                   because Kaggle counts them against the limit
  today's free slots               what tonight's 23:15Z scheduler would send (queue, then
                                   auto-fill), i.e. submit_scheduler.pick() on the VM's runs.csv
  tomorrow and the day after       the same pick order continued: what would go if nothing new
                                   were banked. Slots beyond it show as OPEN (= bank more runs)

Idempotent: the file is a pure function of those sources (no counters, no appends), rows are
in a fixed order, and it is rewritten atomically only when its content changes; the
`generated_utc` stamp alone never triggers a rewrite. Pulling or re-running it any number of
times gives the same file for the same state.
"""
import argparse, csv, json, os, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from config import DAILY_LIMIT  # noqa: E402
import kaggle_io, runlog  # noqa: E402
from submit_scheduler import autofill_on, logged_ids, pick, read_queue  # noqa: E402

OUT = ROOT / "logs" / "slot_lanes.json"
BACK, AHEAD = 2, 2


def ledger():
    f = ROOT / "experiments" / "ledger.csv"
    if not f.exists():
        return {}
    with f.open(newline="", encoding="utf-8") as fh:
        return {r["run_tag"]: r for r in csv.DictReader(fh)}


def fnum(x):
    try:
        return round(float(x), 6)
    except (TypeError, ValueError):
        return None


def card(rid, by_id, led, msg=""):
    """The model card: what the run is, how it scored, what the ledger says about it."""
    r = by_id.get(rid, {})
    tag = r.get("run_tag", "")
    l = led.get(tag, {})
    return {"run_id": rid, "tag": tag or "?", "learner": r.get("learner", ""),
            "oof": fnum(r.get("final_oof_auc")),
            "description": (r.get("description") or msg)[:160],
            "created": (r.get("timestamp_utc") or "")[:16].replace("T", " "),
            "phase": l.get("phase", ""), "axis": l.get("axis", ""), "twin": l.get("twin", ""),
            "role": l.get("role", ""), "verdict": l.get("verdict", ""),
            "one_liner": l.get("one_liner", "")[:240]}


def build(now):
    rows = runlog.read_rows()
    by_id = {r["run_id"]: r for r in rows}
    led = ledger()
    subs = kaggle_io.submissions_table()
    today = now.date()
    days = [today + timedelta(days=k) for k in range(-BACK, AHEAD + 1)]
    keys = {d.isoformat() for d in days}

    used = {k: [] for k in keys}
    for s in sorted(subs, key=lambda s: str(s.get("date", ""))):
        k = str(s.get("date", ""))[:10]
        if k not in keys:
            continue
        msg = s.get("description", "")
        rid = msg[1:msg.index("]")] if msg.startswith("[") and "]" in msg else ""
        st = str(s.get("status", "")).upper()
        state = ("error" if "ERROR" in st else "scored" if s.get("publicScore") else "pending")
        used[k].append({**card(rid, by_id, led, msg), "state": state,
                        "public": fnum(s.get("publicScore")),
                        "submitted": str(s.get("date", ""))[:16]})

    # what the scheduler would send, tonight and on the next nights if nothing new is banked
    done = {m[1:m.index("]")] for m in (s.get("description", "") for s in subs)
            if m.startswith("[") and "]" in m} | logged_ids()
    q = read_queue()
    order = pick(q, rows, done, DAILY_LIMIT * (AHEAD + 1), autofill=autofill_on(now))
    free_today = max(0, DAILY_LIMIT - len(used[today.isoformat()]))
    past_cutoff = (now.hour, now.minute) >= (23, 50)

    lanes, i = [], 0
    for d in days:
        k, off = d.isoformat(), (d - today).days
        slots = list(used[k])
        if off == 0 and not past_cutoff:
            for rid in order[i:i + free_today]:
                slots.append({**card(rid, by_id, led), "state": "tonight",
                              "src": "queue" if rid in q else "auto"})
            i += free_today
        elif off > 0:
            for rid in order[i:i + DAILY_LIMIT]:
                slots.append({**card(rid, by_id, led), "state": "planned",
                              "src": "queue" if rid in q else "auto"})
            i += DAILY_LIMIT
        n_open = max(0, DAILY_LIMIT - len(slots))
        state_open = "unused" if off < 0 or (off == 0 and past_cutoff) else "open"
        slots += [{"state": state_open}] * n_open
        lanes.append({"date": k, "offset": off, "slots": slots})
    return {"daily_limit": DAILY_LIMIT, "today": today.isoformat(),
            "scheduler_utc": "23:15", "queue": q, "lanes": lanes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    now = datetime.now(timezone.utc)
    data = build(now)
    old = None
    if a.out.exists():
        try:
            old = json.loads(a.out.read_text(encoding="utf-8"))
            old.pop("generated_utc", None)
        except ValueError:
            old = None
    if old == data:
        print(f"slot_lanes: unchanged ({a.out})")
        return
    data["generated_utc"] = now.strftime("%Y-%m-%d %H:%M")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, a.out)
    summ = " | ".join(f"{l['date'][5:]} " + " ".join(s.get("tag", "·") if s["state"] not in ("open", "unused")
                      else "_" for s in l["slots"]) for l in data["lanes"])
    print(f"slot_lanes: wrote {a.out}  {summ}")


if __name__ == "__main__":
    main()
