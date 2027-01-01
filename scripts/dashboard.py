#!/usr/bin/env python
"""Regenerate reports/dashboard.html from runs.csv + the curated ledger.

    python scripts/dashboard.py            # writes reports/dashboard.html
    python scripts/dashboard.py --check    # only verify the ledger covers runs.csv

Inputs:
  experiments/runs.csv     machine-written by runlog.py (scores, learner, timestamps)
  experiments/ledger.csv   hand-curated: phase, axis, twin, role, verdict, one_liner per run_tag
  experiments/axes.csv     hand-curated: status and summary per axis
  experiments/techniques.csv  hand-curated catalog; coverage is derived from every run's cfg.json
  reports/eda.json         written by scripts/eda_report.py (optional)
  reports/lb_latest.json + experiments/lb_history.csv   written by scripts/lb_snapshot.py (optional)
  reports/gpu_latest.json  written by scripts/gpu_snapshot.py (optional)
  reports/subs_latest.json written by scripts/subs_snapshot.py (optional): slots per day + tonight
  reports/slot_lanes.json  written by scripts/slot_lanes.py on the VM, pulled by checkin.py (optional)
  experiments/preds/<id>/manifest.json   blend legs (written by blend.py archive)

Update ritual (CLAUDE.md): after every batch collection, fill the ledger verdicts, re-run this,
rewrite STATUS.md, republish the artifact, commit.
"""
import argparse, json, math, sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "dashboard.html"
sys.path[:0] = [str(ROOT / "src")]
from pipeline import DEFAULTS  # noqa: E402
from config import DEADLINE_UTC, DAILY_LIMIT  # noqa: E402
DEADLINE = datetime.fromisoformat(DEADLINE_UTC)
FIRST_DAY = datetime(2026, 12, 1, tzinfo=timezone.utc)
# README section 4 -- the instrument. Set at Checkpoint 1 (Phase 1), then frozen. None
# renders as "not yet measured". (S6E11 values: 0.0007 / 0.000787 / 0.000133.)
GATE1 = 0.00025          # frozen at Checkpoint 1 (Dec 7): max(sigma/slope 0.000242, 4x seed SD)
PUBLIC_SD = 0.000219     # paired public dAUC SD, A0 vs A0s1 (Dec 2)
SEED_FLOOR = 0.000044     # SD of OOF over 6 A0 seeds (Dec 1)
# Contest close: filled in after the private reveal (tag, rank, teams, public_rank, winner).
FINAL = {"tag": "FB1p", "rank": 327, "teams": 3525, "public_rank": 912, "winner": 0.83952}


def load():
    runs = pd.read_csv(ROOT / "experiments/runs.csv")
    led = pd.read_csv(ROOT / "experiments/ledger.csv", dtype=str).fillna("")
    axes = pd.read_csv(ROOT / "experiments/axes.csv", dtype=str).fillna("")
    tech = pd.read_csv(ROOT / "experiments/techniques.csv", dtype=str).fillna("")
    return runs, led, axes, tech


def load_cfgs(runs):
    out = {}
    for _, x in runs.iterrows():
        f = ROOT / str(x.preds_dir) / "cfg.json"
        if f.exists():
            out[x.run_tag] = json.loads(f.read_text())
    return out


def _token(cfg, tok):
    """'a' = key a differs from DEFAULTS; 'a.b' = nested param b differs; 'a=v' = equals v."""
    if "=" in tok:
        k, v = tok.split("=", 1)
        return str(cfg.get(k)) == v
    if "." in tok:
        k, b = tok.split(".", 1)
        return b in cfg.get(k, {}) and cfg[k][b] != DEFAULTS[k].get(b)
    return tok in cfg and cfg[tok] != DEFAULTS[tok]


def matches(cfg, spec):
    # ';' separates alternatives, '+' joins required tokens
    return any(all(_token(cfg, t) for t in alt.split("+")) for alt in spec.split(";"))


def check(runs, led):
    missing = sorted(set(runs.run_tag) - set(led.run_tag))
    dup = led.run_tag[led.run_tag.duplicated()].tolist()
    if missing or dup:
        sys.exit(f"ledger.csv out of date -- missing: {missing}  duplicated: {dup}")


def num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def build(runs, led, axes, tech, cfgs):
    r = runs.drop_duplicates("run_tag", keep="last").set_index("run_tag")
    oof = r.final_oof_auc.to_dict()
    rows = []
    for _, l in led.iterrows():
        t = l.run_tag
        have = t in r.index
        o = num(oof.get(t)) if have else None
        tw = num(oof.get(l.twin)) if l.twin else None
        rows.append({
            "tag": t, "phase": l.phase, "axis": l.axis, "twin": l.twin, "role": l.role,
            "verdict": l.verdict, "note": l.one_liner,
            "learner": r.loc[t, "learner"] if have else "",
            "date": r.loc[t, "timestamp_utc"][:10] if have else "",
            "ts": r.loc[t, "timestamp_utc"] if have else "",
            "oof": o, "pub": num(r.loc[t, "public_lb_score"]) if have else None,
            "prv": num(r.loc[t, "private_lb_score"]) if have else None,
            "delta": (o - tw) if (o is not None and tw is not None) else None,
            "full": bool(have and r.loc[t, "sample_frac"] == 1),
        })

    # Before any probe has been promoted, the baseline is the reference "champion".
    champ = next((x for x in rows if x["verdict"] == "CHAMPION"),
                 next(x for x in rows if x["verdict"] == "BASELINE"))
    if FINAL:                       # contest closed: the final that counted
        champ = next(x for x in rows if x["tag"] == FINAL["tag"])
    legs = {}
    man = ROOT / r.loc[champ["tag"], "preds_dir"] / "manifest.json"
    if man.exists():
        legs = json.loads(man.read_text())["legs"]
    by_tag = {x["tag"]: x for x in rows}
    comp = [{"tag": k, "learner": by_tag.get(k, {}).get("learner", ""),
             "axis": by_tag.get(k, {}).get("axis", ""), "oof": by_tag.get(k, {}).get("oof"),
             "note": by_tag.get(k, {}).get("note", "")} for k in legs]

    phases = {}
    for x in rows:
        if x["ts"] and x["phase"] not in phases and x["phase"] != "0":
            phases[x["phase"]] = x["ts"]

    ax = []
    for _, a in axes.iterrows():
        mine = [x for x in rows if x["axis"] == a.axis]
        best = max((x for x in mine if x["delta"] is not None), key=lambda x: x["delta"], default=None)
        ax.append({"axis": a.axis, "status": a.status, "findings": a.findings, "summary": a.summary,
                   "n": len(mine), "best": best["tag"] if best else "",
                   "bestd": best["delta"] if best else None,
                   "tags": [x["tag"] for x in mine]})

    techs = []
    for _, t in tech.iterrows():
        if t.match:
            used = [g for g, c in cfgs.items() if matches(c, t.match) and by_tag.get(g, {}).get("full")]
        else:
            used = [g for g in t.planned.split(";") if g in by_tag and by_tag[g]["oof"] is not None]
        planned = [g for g in t.planned.split(";") if g and g not in used and g in by_tag]
        # credit a delta only where this technique is what changed vs the twin
        ds = [(by_tag[g]["delta"], g) for g in used if g in by_tag and by_tag[g]["delta"] is not None
              and not (t.match and by_tag[g]["twin"] in cfgs and matches(cfgs[by_tag[g]["twin"]], t.match))]
        best = max(ds, default=None)
        status = "tried" if used else ("running" if any(by_tag[g]["verdict"] in ("RUNNING", "PLANNED") for g in planned)
                                       else "not tried")
        techs.append({"technique": t.technique, "family": t.family, "columns": t.columns,
                      "what": t.what_it_does, "note": t.note, "status": status, "runs": used,
                      "planned": planned, "best": best[1] if best else "", "bestd": best[0] if best else None})

    see = []
    for k in legs:
        c = cfgs.get(k, {})
        see.append({"tag": k, "learner": c.get("learner", ""),
                    "profile": bool(c.get("profile_keys")), "teacher": (c.get("teacher_learner", "lgb") if c.get("teacher") else ""),
                    "cats": c.get("num_as_cat", []), "te": c.get("te_cols", []), "bag": c.get("seed_bag", 1)})

    # public leaderboard, written by scripts/lb_snapshot.py (optional)
    lb = None
    lb_f, lb_h = ROOT / "reports" / "lb_latest.json", ROOT / "experiments" / "lb_history.csv"
    if lb_f.exists():
        lb = json.loads(lb_f.read_text())
        lb["history"] = pd.read_csv(lb_h).to_dict("records") if lb_h.exists() else []

    # Kaggle GPU quota, written by scripts/gpu_snapshot.py (optional)
    gf = ROOT / "reports" / "gpu_latest.json"
    gpu = json.loads(gf.read_text()) if gf.exists() else None

    # submission slots per UTC day and tonight's scheduler picks, by scripts/subs_snapshot.py (optional)
    sf = ROOT / "reports" / "subs_latest.json"
    subs = json.loads(sf.read_text()) if sf.exists() else None

    # 5-day submission lanes with model cards, by scripts/slot_lanes.py on the VM (optional)
    lf = ROOT / "reports" / "slot_lanes.json"
    lanes = json.loads(lf.read_text(encoding="utf-8")) if lf.exists() else None
    if lanes:   # the VM's ledger copy can lag a pull; the laptop's ledger is the curated truth
        L = led.set_index("run_tag")
        for lane in lanes["lanes"]:
            for s in lane["slots"]:
                if s.get("tag") in L.index:
                    x = L.loc[s["tag"]]
                    s.update(phase=x.phase, axis=x.axis, twin=x.twin, role=x.role,
                             verdict=x.verdict, one_liner=x.one_liner[:240])

    # planned next steps, hand-maintained at each checkpoint (optional)
    ns_f = ROOT / "experiments" / "next_steps.csv"
    next_steps = (pd.read_csv(ns_f, dtype=str).fillna("").to_dict("records")
                  if ns_f.exists() else [])

    # training schedule with check-ins (hand-maintained) and the VM's cron check-in log,
    # pulled by scripts/checkin.py (both optional)
    sc_f, ck_f = ROOT / "experiments" / "schedule.csv", ROOT / "experiments" / "checkins.csv"
    schedule = (pd.read_csv(sc_f, dtype=str).fillna("").to_dict("records")
                if sc_f.exists() else [])
    checkins = (pd.read_csv(ck_f, dtype=str).fillna("").tail(12).to_dict("records")
                if ck_f.exists() else [])

    eda_f = ROOT / "reports" / "eda.json"
    eda = json.loads(eda_f.read_text()) if eda_f.exists() else None

    now = datetime.now(timezone.utc)
    # The board is a snapshot: these inputs carry their own "today". If one was written on an
    # earlier UTC day (checkin.py / subs_snapshot.py not re-run), say so on the board and here.
    today = now.strftime("%Y-%m-%d")
    stale = [f"{name} are from {src['today']}" for name, src in
             (("submission slot lanes", lanes), ("slots-today figures", subs))
             if src and src.get("today") and src["today"] != today]
    for msg in stale:
        print(f"WARNING: {msg}, not {today}: run scripts/checkin.py and scripts/subs_snapshot.py first")
    sub = runs[runs.public_lb_score.notna()]
    ps = ROOT / "experiments" / "private_scores.csv"   # every submission, incl. resubmits
    n_subs = len(pd.read_csv(ps)) if ps.exists() else len(sub)
    final = None
    if FINAL and ps.exists() and FINAL["tag"] in r.index:
        final = {**FINAL, "private": num(r.loc[FINAL["tag"], "private_lb_score"])}
    if final:                       # contest closed: drop the live panels
        gpu = subs = lanes = None
        schedule, checkins = [], []
    return {
        "generated": now.strftime("%Y-%m-%d %H:%M UTC"), "stale": stale,
        "days_left": max(0, (DEADLINE - now).days),
        "subs_used": int(n_subs), "subs_unique": int(len(sub)), "subs_total": DAILY_LIMIT * ((DEADLINE - FIRST_DAY).days + 1), "final": final,
        "champ": champ, "comp": comp, "rows": rows, "axes": ax, "phases": phases,
        "gate1": GATE1, "public_sd": PUBLIC_SD, "seed_floor": SEED_FLOOR,
        "n_runs": len(runs), "techs": techs, "see": see, "eda": eda, "lb": lb, "gpu": gpu, "subs": subs, "lanes": lanes,
        "daily_limit": DAILY_LIMIT, "next_steps": next_steps,
        "schedule": schedule, "checkins": checkins,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    runs, led, axes, tech = load()
    check(runs, led)
    if a.check:
        print(f"ledger OK: {len(led)} rows cover {runs.run_tag.nunique()} run tags")
        return
    data = build(runs, led, axes, tech, load_cfgs(runs))
    tpl = (ROOT / "scripts" / "dashboard_template.html").read_text(encoding="utf-8")
    OUT.parent.mkdir(exist_ok=True)
    # Escape <, > and & so text from runs.csv or public-library member names (written by other
    # people) can never close the <script> block it is embedded in. JSON parses the \u escapes back.
    blob = (json.dumps(data, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
    OUT.write_text(tpl.replace("__DATA__", blob), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  ({len(data['rows'])} ledger rows, champion {data['champ']['tag']})")


if __name__ == "__main__":
    main()
