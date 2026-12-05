#!/usr/bin/env python
"""Snapshot the public leaderboard: our rank, the field, and the score curve for the dashboard.

    python scripts/lb_snapshot.py

Downloads the full public leaderboard (Kaggle CLI) into a temp dir and writes
  experiments/lb_history.csv   one row per snapshot: our rank, teams, our score, #1, #10, #100, median
  reports/lb_latest.json       the latest snapshot plus every team's score by rank (no names)
Other teams' names never leave the temp dir. Run it in the dashboard ritual, before dashboard.py.
A second snapshot on the same UTC day replaces that day's row, so the history stays one row per day.
"""
import csv, json, subprocess, sys, tempfile, zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from config import COMPETITION, KAGGLE_USER  # noqa: E402
from kaggle_io import _kaggle_exe  # noqa: E402

HIST = ROOT / "experiments" / "lb_history.csv"
LATEST = ROOT / "reports" / "lb_latest.json"
FIELDS = ["date_utc", "snapshot_utc", "rank", "teams", "score", "top1", "top10", "top100", "median"]


def download():
    tmp = Path(tempfile.mkdtemp(prefix="lb_"))
    subprocess.run([_kaggle_exe(), "competitions", "leaderboard", COMPETITION, "-d", "-p", str(tmp), "-q"],
                   check=True, capture_output=True)
    for z in tmp.glob("*.zip"):
        zipfile.ZipFile(z).extractall(tmp)
    f = next(tmp.glob("*publicleaderboard*.csv"))
    with open(f, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    rows = download()
    scores = sorted((float(r["Score"]) for r in rows), reverse=True)
    ours = [r for r in rows if KAGGLE_USER in r["TeamMemberUserNames"].split(",")]
    if not ours:
        sys.exit(f"{KAGGLE_USER} not found on the public leaderboard ({len(rows)} teams)")
    me = ours[0]
    now = datetime.now(timezone.utc)
    snap = {"date_utc": now.strftime("%Y-%m-%d"), "snapshot_utc": now.strftime("%Y-%m-%d %H:%M"),
            "rank": int(me["Rank"]), "teams": len(rows), "score": float(me["Score"]),
            "top1": scores[0], "top10": scores[min(9, len(scores) - 1)],
            "top100": scores[min(99, len(scores) - 1)], "median": scores[len(scores) // 2]}
    hist = []
    if HIST.exists():
        with open(HIST, newline="") as fh:
            hist = [r for r in csv.DictReader(fh) if r["date_utc"] != snap["date_utc"]]
    hist.append(snap)
    with open(HIST, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(hist)
    LATEST.parent.mkdir(exist_ok=True)
    LATEST.write_text(json.dumps({**snap, "scores": scores}, separators=(",", ":")))
    pct = 100 * snap["rank"] / snap["teams"]
    print(f"public rank {snap['rank']} / {snap['teams']} (top {pct:.0f}%)  ours {snap['score']:.5f}  "
          f"#1 {snap['top1']:.5f}  #10 {snap['top10']:.5f}  #100 {snap['top100']:.5f}  median {snap['median']:.5f}")


if __name__ == "__main__":
    main()
