"""One check-in row: is the GPU busy, are the VM chains alive, will tonight's slots fill?

Runs ON the VM (cron, every 2 h; see the README): appends a row to logs/checkins.csv
there. The laptop's `scripts/checkin.py` copies that file into experiments/ for the
dashboard. Being on cron is the point: Dec 15 lost a whole day of T4 time because TR1b died
20 minutes after launch and nothing looked until a person asked. A check-in that only runs
when a Claude session is open can't catch that; this one runs regardless.

Alerts (the `alerts` column, ';'-separated; empty = healthy):
  GPU idle         no s6e12 kernel RUNNING or QUEUED (the weekly quota is use-it-or-lose-it)
  CPU idle         no tmux chain on the VM
  N unfilled       fewer runs eligible than free slots for tonight's 23:15Z scheduler
  chain FAILED     a chain log written in the last 24 h has FAILED / Traceback / OutOfMemory
"""
import csv
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "logs" / "checkins.csv"
FIELDS = ["ts", "gpu", "kernels", "vm_chains", "slots_free", "would_fill", "tonight",
          "alerts"]
BAD = ("FAILED", "Traceback", "OutOfMemoryError")


def sh(cmd, timeout=120):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, cwd=ROOT).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return ""


def kernels():
    """Our kernels run in the last 24 h with their status. GPU busy = any RUNNING/QUEUED."""
    kag = str(ROOT / ".venv" / "bin" / "kaggle")
    out = sh([kag, "kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "8", "--csv"])
    now, res = time.time(), []
    lines = out.splitlines()   # the CLI prints an "outdated version" warning above the header
    lines = lines[next((i for i, l in enumerate(lines) if l.startswith("ref,")), len(lines)):]
    for row in list(csv.DictReader(lines))[:8]:
        ref, ran = row.get("ref", ""), row.get("lastRunTime", "")
        try:
            t = datetime.fromisoformat(ran.replace("Z", "+00:00"))
            t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
            if now - t.timestamp() > 86400:
                continue
        except ValueError:
            continue
        st = sh([kag, "kernels", "status", ref])
        s = st.split("Status.")[-1].split()[0].strip('".') if "Status." in st else "?"
        res.append((ref.split("/")[-1].replace("s6e12-", ""), s))
    return res


def chains():
    out = sh(["tmux", "ls", "-F", "#S"])
    return [s for s in out.split() if s]


def tonight():
    """Free slots today and the runs the 23:15Z scheduler would send."""
    import runlog
    import kaggle_io
    from submit_scheduler import DAILY_LIMIT, already_done, autofill_on, pick, read_queue
    rows, q = runlog.read_rows(), read_queue()
    free = DAILY_LIMIT - kaggle_io.submissions_today_utc()
    picks = pick(q, rows, already_done(), DAILY_LIMIT, autofill=autofill_on())
    tag = {r["run_id"]: r.get("run_tag", "") for r in rows}
    return free, [tag[p] for p in picks[:max(free, 0)]]


def failed_chains():
    bad, now = [], time.time()
    for f in (ROOT / "logs").glob("vm_*.log"):
        if now - f.stat().st_mtime > 86400:
            continue
        tail = f.read_text(errors="replace")[-20000:]
        if any(b in tail for b in BAD):
            bad.append(f.stem)
    return bad


def main():
    ks, cs = kernels(), chains()
    busy = [k for k, s in ks if s in ("RUNNING", "QUEUED")]
    try:
        free, picks = tonight()
    except Exception as e:  # Kaggle API down: still log the rest
        free, picks = -1, []
        print(f"tonight(): {e}", file=sys.stderr)
    alerts = []
    if not busy:
        alerts.append("GPU idle")
    if not cs:
        alerts.append("CPU idle")
    if free > len(picks):
        alerts.append(f"{free - len(picks)} unfilled")
    alerts += [f"{c} FAILED" for c in failed_chains()]
    row = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
           "gpu": "busy" if busy else "idle",
           "kernels": " ".join(f"{k}:{s}" for k, s in ks),
           "vm_chains": " ".join(cs), "slots_free": free, "would_fill": len(picks),
           "tonight": " ".join(picks), "alerts": "; ".join(alerts)}
    new = not OUT.exists()
    with OUT.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
