"""Per-life and per-cohort numbers, recomputed from the logs with the framework's own (current) summary code.

Using one version of the summary code for every cohort keeps the definitions the same across versions
(the summaries stored in logs/cohorts/ were each written by the framework version that ran that cohort).
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from adam import cohort as C
from adam.config import Config

ROOT = Path(__file__).resolve().parents[1]
NEEDS = ("survival", "rest", "competence", "autonomy", "novelty")
# What each cohort was (framework version it ran under is read from the logs; this is only the label and the order).
COHORTS = ("c1", "c2", "c3", "c4", "c5", "c6")
KEEP = ("id", "version", "status", "cause", "days", "thoughts", "spent_brain", "balance", "earned", "truncated",
        "missed", "unread", "cut_short", "acts", "loud", "pinned", "flat", "sleep_h_per_day", "nap_h_per_day", "sleeps",
        "sleepless_n", "again_n", "void_share", "panics", "strain_max", "depth", "account_requests", "traits",
        "world_seed", "seed_usd", "rent_usd_per_day", "stage_first", "hot_share")
# What a thought ended in, grouped for the paper (keys of decisions.jsonl: act, tool, gut.kind).
DID = ("own project", "look at the market", "market work", "diary", "read the web", "request to keeper", "acted on a job that was gone",
       "wait / recall / drop", "sleep", "no action")
FELT_EN = {"踏实": "settled", "失望": "disappointed", "新鲜": "fresh", "泄气": "deflated", "得意": "pleased", "松了口气": "relieved",
           "痛快": "gratified", "底气": "confident", "憋屈": "stifled", "发慌": "panic"}


def _did(d: dict) -> str:
    act = d.get("act")
    if act != "do":
        return {"sleep": "sleep", "wait": "wait / recall / drop", "recall": "wait / recall / drop",
                "drop": "wait / recall / drop"}.get(act, "no action")
    kind = str((d.get("gut") or {}).get("kind") or d.get("tool") or "")
    if kind == "sandbox:none":
        return "acted on a job that was gone"
    if kind == "sandbox:look":
        return "look at the market"
    if kind.startswith("sandbox"):
        return "market work"
    return {"project": "own project", "diary": "diary", "request_account": "request to keeper"}.get(
        kind, "read the web" if kind.startswith(("read_web", "http_api")) else "no action")


def _scan(life_id: str) -> dict:
    """One pass over a life's decisions: what its thoughts ended in, and which feeling words the framework recorded."""
    did, felt = Counter(), Counter()
    path = ROOT / "logs" / "lives" / life_id / "decisions.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("kind") != "thought":
                    continue
                did[_did(d)] += 1
                word = (d.get("appraisal") or {}).get("word")
                if word:
                    felt[FELT_EN.get(word, word)] += 1
    return {"did": dict(did), "felt": dict(felt)}


def _cfg() -> Config:
    cfg = Config()
    cfg.paths.data_dir, cfg.paths.logs_dir = str(ROOT / "snapshots" / "data"), str(ROOT / "logs")
    return cfg


def life_rows() -> list[dict]:
    """One row per life in the repository (cohort lives and the three early single lives)."""
    cfg = _cfg()
    rows = []
    for home in sorted((ROOT / "snapshots" / "data" / "lives").iterdir()):
        if not (home / "life.json").is_file():
            continue
        cohort = home.name.split("-")[0] if home.name[:1] == "c" else "single"
        r = C._row(cfg, Path(f"{home.name}.yaml"), name="" if cohort == "single" else cohort)
        meta = json.loads((home / "life.json").read_text(encoding="utf-8"))
        row = {k: r.get(k) for k in KEEP}
        row["cohort"] = cohort
        row.update(_scan(home.name))
        if cohort == "single" and row["days"] > 1000:      # the two v0.2 smoke runs kept no birth time on their own clock
            row["days"] = None
        row["prompt_version"] = meta.get("prompt_version")
        row["born_at"] = meta.get("born_at")
        row["brain"] = meta.get("brain") or "mock"
        row["simulated_clock"] = bool((meta.get("own") or {}).get("simulated", True))
        rows.append(row)
    return rows


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def cohort_rows(lives: list[dict]) -> list[dict]:
    out = []
    for name in COHORTS:
        mine = [r for r in lives if r["cohort"] == name]
        if not mine:
            continue
        out.append({
            "cohort": name, "version": mine[0]["version"], "prompt_version": mine[0]["prompt_version"],
            "born_at": min(r["born_at"] for r in mine), "lives": len(mine),
            "thoughts": sum(r["thoughts"] for r in mine), "thoughts_per_life": [r["thoughts"] for r in mine],
            "days_median": _med(r["days"] for r in mine), "days_range": [min(r["days"] for r in mine), max(r["days"] for r in mine)],
            "spent_usd": round(sum(r["spent_brain"] for r in mine), 2),
            "usd_per_thought": round(sum(r["spent_brain"] for r in mine) / max(1, sum(r["thoughts"] for r in mine)), 5),
            "thoughts_per_day_median": _med(r["thoughts"] / r["days"] for r in mine if r["days"]),
            "loud_median": {k: _med((r["loud"] or {}).get(k) for r in mine) for k in NEEDS},
            "loud_by_life": {k: [(r["loud"] or {}).get(k) for r in mine] for k in NEEDS},
            "sleep_h_per_day_median": _med(r["sleep_h_per_day"] for r in mine),
            "sleep_h_per_day": [r["sleep_h_per_day"] for r in mine],
            "truncated_median": _med(r["truncated"] for r in mine), "missed_median": _med(r["missed"] for r in mine),
            "again_n": [r["again_n"] for r in mine], "void_share_median": _med(r["void_share"] for r in mine),
            "account_requests": sum(sum((r["account_requests"] or {}).values()) for r in mine),
            "unread_median": _med(r["unread"] for r in mine), "cut_short_median": _med(r["cut_short"] for r in mine),
            "missed_by_life": [r["missed"] for r in mine], "truncated_by_life": [r["truncated"] for r in mine],
            "thoughts_per_day": [round(r["thoughts"] / r["days"], 1) if r["days"] else None for r in mine],
            "did": {k: sum(r["did"].get(k, 0) for r in mine) for k in DID},
            "felt": dict(Counter({k: sum(r["felt"].get(k, 0) for r in mine) for k in FELT_EN.values()}).most_common()),
            "earned_usd": round(sum(r["earned"] or 0 for r in mine), 2),
            "ended": sorted({(r["status"], (r["cause"] or "")[:40]) for r in mine}),
            "seed_usd": mine[0]["seed_usd"], "rent_usd_per_day": mine[0]["rent_usd_per_day"],
        })
    return out


def run(out_dir: Path) -> dict:
    lives = life_rows()
    data = {"lives": lives, "cohorts": cohort_rows(lives),
            "totals": {"lives": len(lives), "thoughts": sum(r["thoughts"] for r in lives),
                       "spent_usd": round(sum(r["spent_brain"] for r in lives), 2),
                       "cohort_lives": sum(r["cohort"] != "single" for r in lives),
                       "cohort_thoughts": sum(r["thoughts"] for r in lives if r["cohort"] != "single"),
                       "cohort_spent_usd": round(sum(r["spent_brain"] for r in lives if r["cohort"] != "single"), 2),
                       "real_brain_thoughts": sum(r["thoughts"] for r in lives if r["brain"] != "mock"),
                       "felt": dict(Counter({k: sum(r["felt"].get(k, 0) for r in lives) for k in FELT_EN.values()}).most_common()),
                       "account_requests": sum(sum((r["account_requests"] or {}).values()) for r in lives)}}
    (out_dir / "cohorts.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data
