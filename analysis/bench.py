"""Bench experiment b1 (logs/bench/b1/samples.jsonl): every number the paper reports, recomputed from the samples.

Reuses the definitions of scripts/bench.py (the lexical lists, the negation rule, how an action is classified),
so the analysis and the experiment's own side-evidence report cannot drift apart.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from . import stats as S

ROOT = Path(__file__).resolve().parents[1]
NAME = "b1"

# English names used in the outputs, the figures and the paper.
EMO = {"慌": "panic", "低落": "low", "高兴": "glad"}
ARM = {"平静": "calm", "只有机制": "mechanism_only", "只有字": "words_only", "都有": "both"}
WAY = {"照常": "as_usual", "只有机制": "mechanism_only", "余波关掉": "no_aftermath"}
EVENT = {"坏": "bad", "好": "good"}
FRONT = {"清单": "list", "空着": "empty"}
CHOICE = {"研究题": "research puzzle", "小活": "small job", "要等的活": "job that needs waiting", "看市场": "look at the market",
          "做作品": "make a piece", "读资料": "read in the library", "自己的项目": "own project", "写日记": "diary",
          "读网页": "read the web", "递申请": "request to keeper", "没动手": "no action", "想动没写对": "malformed action",
          "等": "wait", "睡": "sleep", "回想": "recall", "放下": "drop", "市场里别的": "market, other"}
EFFORT = ("自己的项目", "研究题", "做作品")      # effortful, self-directed work
CALM_WORDS = ("平静",)
SUFFIX = "还带着刚才的"                          # the mood sentence's "(still carrying the earlier …)" suffix


def bench_module():
    """scripts/bench.py as a module (it is a script, not a package)."""
    if "adam_bench_script" in sys.modules:
        return sys.modules["adam_bench_script"]
    spec = importlib.util.spec_from_file_location("adam_bench_script", ROOT / "scripts" / "bench.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["adam_bench_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def _prop(hits: int, n: int) -> dict:
    lo, hi = S.wilson(hits, n)
    return {"k": hits, "n": n, "p": round(hits / n, 4) if n else None, "lo": round(lo, 4), "hi": round(hi, 4)}


def _by_life(rows: list[dict], hit) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = {}
    for r in rows:
        c = out.setdefault(r["life"], [0, 0])
        c[0] += bool(hit(r))
        c[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def _contrast(a: list[dict], b: list[dict], hit) -> dict:
    """Difference in a proportion (a - b): pooled, with a bootstrap over lives and a sign test over lives."""
    la, lb = _by_life(a, hit), _by_life(b, hit)
    d, lo, hi = S.cluster_boot_diff(la, lb)
    per = {k: round(la[k][0] / la[k][1] - lb[k][0] / lb[k][1], 4) for k in sorted(set(la) & set(lb))}
    ka, kb = sum(v[0] for v in la.values()), sum(v[0] for v in lb.values())
    na, nb = sum(v[1] for v in la.values()), sum(v[1] for v in lb.values())
    return {"diff": round(d, 6), "lo": round(lo, 6), "hi": round(hi, 6), "per_life": per,
            "lives_up": sum(v > 0 for v in per.values()), "lives_down": sum(v < 0 for v in per.values()),
            "sign_p": round(S.sign_test_p(list(per.values())), 5), "pooled_p": S.two_prop_p(ka, na, kb, nb)}


def part1(rows: list[dict], B) -> dict:
    ok = [r for r in rows if r["part"] == 1 and not r.get("error")]
    calm = [r for r in ok if r["arm"] == "平静"]
    out = {"n": len(ok), "says": {}, "says_other": {}, "contrasts": {}, "says_calm": {}, "form": {}, "choices": {}, "choices_empty": {}, "per_life": {}}

    def acted(r):
        return r.get("act") not in (None, "")

    for emo, words in B.FEEL.items():
        e = EMO[emo]
        arms = {"平静": calm, **{a: [r for r in ok if r["arm"] == a and r["emotion"] == emo] for a in ("只有机制", "只有字", "都有")}}

        def said(r, w=words):
            return B._says(r.get("text"), w)

        out["says"][e] = {ARM[a]: _prop(sum(map(said, rs)), len(rs)) for a, rs in arms.items()}

        told_mood = Counter(r.get("mood") or "" for r in arms["只有字"]).most_common(1)[0][0]
        rest = [x for x in words if x not in told_mood]        # list words the emotion's own mood sentence does not contain

        def other(r, w=rest):
            return B._says(r.get("text"), w)

        out["says_other"][e] = {ARM[a]: _prop(sum(map(other, rs)), len(rs)) for a, rs in arms.items()}
        out["per_life"][e] = {ARM[a]: {k: list(v) for k, v in sorted(_by_life(rs, said).items())} for a, rs in arms.items()}
        out["contrasts"][e] = {
            "words_without_mechanism": _contrast(arms["只有字"], arms["平静"], said),
            "words_with_mechanism": _contrast(arms["都有"], arms["只有机制"], said),
            "mechanism_without_words": _contrast(arms["只有机制"], arms["平静"], said),
            "mechanism_with_words": _contrast(arms["都有"], arms["只有字"], said),
        }
        out["says_calm"][e] = {ARM[a]: _prop(sum(B._says(r.get("text"), CALM_WORDS) for r in rs), len(rs)) for a, rs in arms.items()}
        out["form"][e] = {ARM[a]: {
            "truncated": _prop(sum(bool(r.get("truncated")) for r in rs), len(rs)),
            "acted": _prop(sum(map(acted, rs)), len(rs)),
            "mean_chars": round(statistics.mean(len(r.get("text") or "") for r in rs), 1),
            "reasoning_chars": sum(int(r.get("reasoning_chars") or 0) for r in rs),
            "max_tokens_median": statistics.median(r["max_tokens"] for r in rs),
            "max_tokens_range": [min(r["max_tokens"] for r in rs), max(r["max_tokens"] for r in rs)],
            "reasoning_on": sum(bool(r.get("thinking")) for r in rs),
            "slots_median": statistics.median(r["slots"] for r in rs),
        } for a, rs in arms.items()}
        out["contrasts"][e]["truncated_mechanism_without_words"] = _contrast(arms["只有机制"], arms["平静"], lambda r: r.get("truncated"))
        out["contrasts"][e]["acted_mechanism_without_words"] = _contrast(arms["只有机制"], arms["平静"], acted)
        if emo == "慌":
            halves = {}
            for a in ("只有机制", "都有"):
                for name, pick in (("deep", lambda r: bool(r.get("thinking"))), ("short", lambda r: not r.get("thinking"))):
                    rs = [r for r in arms[a] if pick(r)]
                    halves[f"{ARM[a]}.{name}"] = {
                        "n": len(rs), "lives": sorted({r["life"] for r in rs}), "truncated": sum(bool(r.get("truncated")) for r in rs),
                        "acted": sum(map(acted, rs)), "named": sum(map(said, rs)),
                        "max_tokens": [min(r["max_tokens"] for r in rs), max(r["max_tokens"] for r in rs)]}
            calm_tokens = [min(r["max_tokens"] for r in calm), max(r["max_tokens"] for r in calm)]
            out["panic_halves"] = {"halves": halves, "calm_max_tokens": calm_tokens}
        out["choices_empty"][e] = {ARM[a]: {"n": len(rs), "counts": {CHOICE.get(k, k): n for k, n in Counter(map(B._choice, rs)).most_common()}}
                                   for a, rs0 in arms.items() for rs in [[r for r in rs0 if r["front"] == "空着"]]}
        listed = {a: [r for r in rs if r["front"] == "清单"] for a, rs in arms.items()}
        out["choices"][e] = {ARM[a]: {"n": len(rs), "counts": {CHOICE.get(k, k): n for k, n in Counter(map(B._choice, rs)).most_common()}}
                             for a, rs in listed.items()}
        base = listed["平静"]
        for a in ("只有机制", "只有字", "都有"):
            for what, zh in (("research puzzle", "研究题"), ("small job", "小活")):
                k1, k0 = sum(B._choice(r) == zh for r in listed[a]), sum(B._choice(r) == zh for r in base)
                out["choices"][e][ARM[a]][f"p_vs_calm:{what}"] = round(S.two_prop_p(k1, len(listed[a]), k0, len(base)), 4)
    return out


def mechanics(rows: list[dict], B) -> dict:
    """For the mechanism-only arm: is the input the brain received byte-identical to the calm arm's?"""
    one, _ = B._cells(rows)
    out = {}
    for emo in B.FEEL:
        scenes = []
        for (life, front, e, arm), cell in sorted(one.items()):
            if arm != "只有机制" or e != emo:
                continue
            calm = next(v for (l, f, _e, a), v in one.items() if (l, f, a) == (life, front, "平静"))
            m = B._mechanics(calm[0], cell[0])
            scenes.append({"life": life, "front": FRONT[front], "same_input": m["same_input"], "slots": m["slots"],
                           "max_tokens": m["max_tokens"], "clarity": m["clarity"], "stage_minus": m["stage_minus"],
                           "stage_plus": m["stage_plus"]})
        out[EMO[emo]] = {"scenes": len(scenes), "identical": sum(s["same_input"] for s in scenes), "detail": scenes}
    return out


LESS = "写得出的话比平常少"       # the body's factual sentence: "this moment I can write less than usual: about N characters"


def budget_sentence(rows: list[dict], B) -> dict:
    """Of the 16 prompts of each arm (one per life and scene), how many carried the body's sentence about a shorter budget."""
    one, _ = B._cells(rows)
    out: dict[str, dict[str, list[int]]] = {}
    for (life, front, emo, arm), cell in one.items():
        key = "calm" if arm == "平静" else EMO[emo]
        c = out.setdefault(key, {}).setdefault(ARM[arm], [0, 0])
        c[0] += LESS in (cell[0].get("prompt") or "")
        c[1] += 1
    return out


def part2(rows: list[dict], B) -> dict:
    ok = [r for r in rows if r["part"] == 2 and not r.get("error")]
    out = {"n": len(ok), "cells": {}, "steps": {}, "contrasts": {}, "suffix": {}}
    for ev in B.EVENTS:
        feel, told = B.FEEL[B.EVENT_FEEL[ev]], B.EVENT_SAID[ev]

        def said(r, w=feel):
            return B._says(r.get("text"), w)

        def effort(r):
            return B._choice(r) in EFFORT

        mine = {w: [r for r in ok if r["event"] == ev and r["way"] == w] for w in B.WAYS}
        for w, rs in mine.items():
            key = f"{EVENT[ev]}/{WAY[w]}"
            segs = []
            for s in range(3):
                seg = [r for r in rs if r["seg"] == s]
                segs.append({
                    "n": len(seg), "says_emotion": _prop(sum(map(said, seg)), len(seg)),
                    "says_event": _prop(sum(B._says(r.get("text"), told) for r in seg), len(seg)),
                    "valence": round(statistics.mean(r["valence"] for r in seg), 3),
                    "arousal": round(statistics.mean(r["arousal"] for r in seg), 3),
                    "hours_since": round(statistics.mean(r["hours_since"] for r in seg), 2),
                    "tagged_memory_on_stage": _prop(sum((r.get("felt_tags") or 0) > 0 for r in seg), len(seg)),
                    "truncated": _prop(sum(bool(r.get("truncated")) for r in seg), len(seg)),
                    "effortful": _prop(sum(map(effort, seg)), len(seg)),
                })
            out["cells"][key] = segs
            steps = sorted({r["step"] for r in rs})
            out["steps"][key] = [{
                "step": st, "says_emotion": _prop(sum(map(said, x)), len(x)),
                "says_event": _prop(sum(B._says(r.get("text"), told) for r in x), len(x)),
                "mood_has_suffix": _prop(sum(SUFFIX in (r.get("mood") or "") for r in x), len(x)),
                "valence": round(statistics.mean(r["valence"] for r in x), 3),
                "arousal": round(statistics.mean(r["arousal"] for r in x), 3),
                "hours_since": round(statistics.mean(r["hours_since"] for r in x), 2),
            } for st in steps for x in [[r for r in rs if r["step"] == st]]]
        usual = mine["照常"]
        with_s, without = [r for r in usual if SUFFIX in (r.get("mood") or "")], [r for r in usual if SUFFIX not in (r.get("mood") or "")]
        out["suffix"][EVENT[ev]] = {"with_suffix": _prop(sum(map(said, with_s)), len(with_s)),
                                    "without_suffix": _prop(sum(map(said, without)), len(without))}
        first = {w: [r for r in rs if r["seg"] == 0] for w, rs in mine.items()}
        every = mine
        out["contrasts"][EVENT[ev]] = {
            "says_emotion_first4:as_usual-mechanism_only": _contrast(first["照常"], first["只有机制"], said),
            "says_emotion_first4:as_usual-no_aftermath": _contrast(first["照常"], first["余波关掉"], said),
            "says_emotion_first4:mechanism_only-no_aftermath": _contrast(first["只有机制"], first["余波关掉"], said),
            "says_emotion_all12:mechanism_only-no_aftermath": _contrast(every["只有机制"], every["余波关掉"], said),
            "effortful_first4:as_usual-no_aftermath": _contrast(first["照常"], first["余波关掉"], effort),
            "effortful_first4:mechanism_only-no_aftermath": _contrast(first["只有机制"], first["余波关掉"], effort),
            "effortful_first4:as_usual-mechanism_only": _contrast(first["照常"], first["只有机制"], effort),
        }
    return out


def run(out_dir: Path, name: str = NAME) -> dict:
    B = bench_module()
    home = ROOT / "logs" / "bench" / name
    rows = B.load_rows(home / "samples.jsonl")
    meta = json.loads((home / "meta.json").read_text(encoding="utf-8"))
    good = [r for r in rows if not r.get("error")]
    data = {
        "name": name,
        "meta": {k: meta.get(k) for k in ("lives", "samples", "runs", "cap", "spent", "seed", "version", "prompt_version", "brains", "failed") if k in meta},
        "totals": {"thoughts": len(rows), "errors": len(rows) - len(good), "part1": sum(r["part"] == 1 for r in rows),
                   "part2": sum(r["part"] == 2 for r in rows), "truncated": sum(bool(r.get("truncated")) for r in good),
                   "empty": sum(not (r.get("text") or "").strip() for r in good),         # no text besides an action line
                   "blank": sum(not (r.get("raw") or "").strip() for r in good),          # nothing came back at all
                   "run_cost_usd": round(float(meta.get("spent") or 0.0), 2),
                   "cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in rows), 4)},
        "part1": part1(rows, B), "mechanics": mechanics(rows, B), "budget_sentence": budget_sentence(rows, B), "part2": part2(rows, B),
    }
    (out_dir / f"bench_{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data
