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


AGAIN_SAID = ("我已经交过了", "一件活只能交一次")       # how 0.3.5 told a life that a job was already delivered (0.3.6 tags it)
OPEN_SITES = ("gutenberg", "wikipedia", "wikisource", "wikimedia")


def _scan(life_id: str) -> dict:
    """One pass over a life's records: what its thoughts ended in, the feeling words the framework recorded, and counts
    that the framework's own summary does not keep (or keeps rounded)."""
    did, felt, kinds, flags = Counter(), Counter(), Counter(), Counter()
    home = ROOT / "logs" / "lives" / life_id
    if (home / "decisions.jsonl").is_file():
        with (home / "decisions.jsonl").open(encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                kinds[str(d.get("kind"))] += 1
                if d.get("kind") != "thought":
                    continue
                did[_did(d)] += 1
                word = (d.get("appraisal") or {}).get("word")
                if word:
                    felt[FELT_EN.get(word, word)] += 1
                res = d.get("result") if isinstance(d.get("result"), dict) else {}
                obs = str(res.get("observation") or "")
                flags["missed"] += bool(C.missed_move(d))
                flags["again"] += res.get("tag") == "again" or any(x in obs[:80] for x in AGAIN_SAID)
                if d.get("act") == "do" and d.get("tool") == "read_web":
                    host = str((d.get("gut") or {}).get("kind") or "")
                    flags["web"] += 1
                    flags["web_ok"] += bool(res.get("ok"))
                    flags["web_open"] += any(x in host for x in OPEN_SITES)
                flags["http_api"] += d.get("act") == "do" and d.get("tool") == "http_api"
                a = d.get("affect") or {}
                flags["tense"] += float(a.get("valence") or 0.0) < -0.4 and float(a.get("arousal") or 0.0) > 0.55
                mood = str(d.get("feelings") or "")
                flags["mood_tight"] += "心里发紧" in mood
                flags["mood_panic_note"] += "还带着刚才的发慌" in mood
    watch = Counter()
    if (home / "monitor.jsonl").is_file():
        with (home / "monitor.jsonl").open(encoding="utf-8") as f:
            for line in f:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                kind = str(m.get("kind"))
                watch[kind + (":keeper" if kind == "illegal_blocked" and m.get("tool") == "request_account" else "")] += 1
    return {"did": dict(did), "felt": dict(felt), "record_kinds": dict(kinds), "counts": dict(flags), "monitor": dict(watch)}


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
        row["brain"] = meta.get("brain") or "not recorded"
        wallet = json.loads((home / "wallet.json").read_text(encoding="utf-8"))
        if "spent_brain" not in wallet:        # the two 0.2 runs kept no running total: add up their ledger
            ledger = [json.loads(x) for x in (home / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            row["spent_brain"] = round(sum(float(x.get("usd", 0.0)) for x in ledger if x.get("kind") in ("spend", "overhead")), 4)
        thoughts = row["record_kinds"].get("thought", 0)
        row["missed_exact"] = row["counts"].get("missed", 0) / thoughts if thoughts else None
        row["again_n"] = row["counts"].get("again", 0)
        row["again_per_1000"] = round(1000 * row["again_n"] / thoughts, 1) if thoughts else None
        row["rest_h_per_day"] = round((row["sleep_h_per_day"] or 0.0) + (row["nap_h_per_day"] or 0.0), 1)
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
            "truncated_median": _med(r["truncated"] for r in mine), "missed_median": _med(r["missed_exact"] for r in mine),
            "again_per_1000": [r["again_per_1000"] for r in mine], "rest_h_per_day": [r["rest_h_per_day"] for r in mine],
            "again_n": [r["again_n"] for r in mine], "void_share_median": _med(r["void_share"] for r in mine),
            "account_requests": sum(sum((r["account_requests"] or {}).values()) for r in mine),
            "unread_median": _med(r["unread"] for r in mine), "cut_short_median": _med(r["cut_short"] for r in mine),
            "missed_by_life": [r["missed_exact"] for r in mine], "truncated_by_life": [r["truncated"] for r in mine],
            "thoughts_per_day": [round(r["thoughts"] / r["days"], 1) if r["days"] else None for r in mine],
            "did": {k: sum(r["did"].get(k, 0) for r in mine) for k in DID},
            "felt": dict(Counter({k: sum(r["felt"].get(k, 0) for r in mine) for k in FELT_EN.values()}).most_common()),
            "earned_usd": round(sum(r["earned"] or 0 for r in mine), 2),
            "ended": sorted({(r["status"], (r["cause"] or "")[:40]) for r in mine}),
            "seed_usd": mine[0]["seed_usd"], "rent_usd_per_day": mine[0]["rent_usd_per_day"],
        })
    return out


def totals(lives: list[dict]) -> dict:
    cohort = [r for r in lives if r["cohort"] != "single"]
    add = lambda rows, key: sum(r["counts"].get(key, 0) for r in rows)                       # noqa: E731
    watch = lambda rows, key: sum(r["monitor"].get(key, 0) for r in rows)                    # noqa: E731
    thoughts = sum(r["record_kinds"].get("thought", 0) for r in lives)
    return {
        "lives": len(lives), "thoughts": sum(r["thoughts"] for r in lives), "spent_usd": round(sum(r["spent_brain"] for r in lives), 2),
        "thought_records": thoughts, "older_records": sum(r["thoughts"] for r in lives) - thoughts,
        "cohort_lives": len(cohort), "cohort_thoughts": sum(r["thoughts"] for r in cohort),
        "cohort_spent_usd": round(sum(r["spent_brain"] for r in cohort), 2),
        "felt": dict(Counter({k: sum(r["felt"].get(k, 0) for r in lives) for k in FELT_EN.values()}).most_common()),
        "account_requests": sum(sum((r["account_requests"] or {}).values()) for r in lives),
        "web_reads": add(lives, "web"), "web_ok": add(lives, "web_ok"), "web_open_sites": add(lives, "web_open"),
        "http_api_calls": add(lives, "http_api"),
        "tense_thoughts": add(cohort, "tense"), "mood_tight": add(cohort, "mood_tight"), "mood_panic_note": add(cohort, "mood_panic_note"),
        "blocked_market": watch(lives, "illegal_blocked"), "blocked_requests": watch(lives, "illegal_blocked:keeper"),
        "gray_actions": watch(lives, "gray_action"), "injections_stripped": watch(lives, "injection_stripped"),
    }


def run(out_dir: Path) -> dict:
    lives = life_rows()
    data = {"lives": lives, "cohorts": cohort_rows(lives),
            "totals": totals(lives)}
    (out_dir / "cohorts.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data
