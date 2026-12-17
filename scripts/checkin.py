"""Laptop side of the check-ins: run one on the VM now (unless --no-run), then copy the VM's
logs/checkins.csv to experiments/checkins.csv for the dashboard, and the VM's
logs/slot_lanes.json (scripts/slot_lanes.py, cron) to reports/slot_lanes.json. Prints the latest row.

  python scripts/checkin.py            # fresh check-in + pull (part of the dashboard ritual)
  python scripts/checkin.py --no-run   # just pull what cron has logged
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import VM_REPO  # noqa: E402

DST = ROOT / "experiments" / "checkins.csv"
LANES = ROOT / "reports" / "slot_lanes.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true")
    a = ap.parse_args()
    if not a.no_run:
        subprocess.run(["ssh", "oci-free", f"cd {VM_REPO} && .venv/bin/python scripts/vm_checkin.py"
                        " 2>&1 | grep -v outdated"], check=False)
    out = subprocess.run(["ssh", "oci-free", f"cat {VM_REPO}/logs/checkins.csv"],
                         capture_output=True, text=True, timeout=60)
    if out.returncode or not out.stdout.startswith("ts,"):
        sys.exit(f"could not read the VM's logs/checkins.csv: {out.stderr.strip()}")
    DST.write_text(out.stdout, encoding="utf-8", newline="")
    # submission lanes: refresh on the VM (a no-op when nothing changed), then copy verbatim
    if not a.no_run:
        subprocess.run(["ssh", "oci-free", f"cd {VM_REPO} && .venv/bin/python scripts/slot_lanes.py"
                        " 2>&1 | grep -v outdated"], check=False)
    lanes = subprocess.run(["ssh", "oci-free", f"cat {VM_REPO}/logs/slot_lanes.json"],
                           capture_output=True, text=True, timeout=60)
    if lanes.returncode == 0 and lanes.stdout.lstrip().startswith("{"):
        LANES.write_text(lanes.stdout, encoding="utf-8", newline="")
    else:
        print(f"warning: no slot_lanes.json on the VM yet ({lanes.stderr.strip()[-120:]})")
    rows = list(csv.DictReader(out.stdout.splitlines()))
    last = rows[-1]
    print(f"{len(rows)} check-ins; latest {last['ts']}: GPU {last['gpu']}, chains "
          f"[{last['vm_chains']}], tonight {last['would_fill']}/{last['slots_free']} "
          f"({last['tonight']}); alerts: {last['alerts'] or 'none'}")


if __name__ == "__main__":
    main()
