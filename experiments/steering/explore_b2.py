#!/usr/bin/env python3
"""Exploratory looks at stage 2's outputs, done after the pre-registered gates were decided. Nothing here changes a verdict.

1. Gates 1 and 2 again, scored by the rater instead of the backup word lists (the rater missed the pre-registered
   validity check by one emotion, 6 of 8, so the verdicts used the word lists).
2. The word lists on the teacher outputs: do they move with 'a bit' vs 'very' at all?
3. The risk probe: what the unanswered outputs say, and the comparisons without the 20% rule.

    python explore_b2.py      # reads channel2_out/, needs no GPU
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel_b2 as c  # noqa: E402
import steer_b1 as sb  # noqa: E402


def main() -> int:
    judged = {(r["scene"], r["arm"], r["i"]): r["scores"] for r in c.read("judge_shard*.jsonl")}
    gen = c.read("gen_shard*.jsonl")
    teach = [r for r in c.read("teach_shard*.jsonl") if c.held_out(r["scene"])]
    out = ["# Exploratory, after the gates (no verdict changes)\n"]

    def J(rows, arm, e):
        by = defaultdict(list)
        for r in rows:
            if r["arm"] == arm:
                v = judged.get((r["scene"], r["arm"], r["i"]), {}).get(e)
                if v is not None:
                    by[r["scene"]].append(float(v))
        return by

    def m(by):
        return c.mean([v for vs in by.values() for v in vs])

    out += ["## 1a. Strength, scored by the rater (0-10)\n", "| emotion | 0.35 | 0.65 | 1.0 | 1.0 - 0.35 [95% CI] | in order |",
            "|---|---:|---:|---:|---|---|"]
    k = 0
    for e in c.EMO:
        v = [m(J(gen, f"c|{e}:{s:g}", e)) for s in (c.WEAK, c.MID, c.STRONG)]
        d, lo, hi = c.boot_diff(J(gen, f"c|{e}:1", e), J(gen, f"c|{e}:0.35", e))
        ok = v[0] < v[1] < v[2] and lo > 0
        k += ok
        out.append(f"| {e} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {'yes' if ok else 'no'} |")
    out.append(f"\n{k} of 8 would pass the strength rule with the rater.\n")

    out += ["## 1b. Mixtures, scored by the rater\n", "| mixture | part | mixture | channel calm | difference [95% CI] |",
            "|---|---|---:|---:|---|"]
    for a, b in c.MIXES:
        arm = f"c|{a}:{c.MID:g}+{b}:{c.MID:g}"
        for e in (a, b):
            d, lo, hi = c.boot_diff(J(gen, arm, e), J(gen, "c|calm", e))
            out.append(f"| {a}+{b} | {e} | {m(J(gen, arm, e)):.2f} | {m(J(gen, 'c|calm', e)):.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")

    out += ["\n## 2. Body against words, scored by the rater\n", "| emotion | R |", "|---|---:|"]
    rs = []
    for e in c.EMO:
        den = m(J(gen, f"c|{e}:1", e)) - m(J(gen, "c|calm", e))
        num = m(J(gen, f"k|{e}:1", e)) - m(J(gen, "k|calm", e))
        r_ = num / den if den >= 1 else float("nan")
        rs.append(r_)
        out.append(f"| {e} | {r_:.2f} |")
    out.append(f"\nMean R: {c.mean([x for x in rs if x == x]):.2f}\n")

    out += ["## 3. The backup word lists on the teacher outputs (words in the mood line)\n",
            "| emotion | calm | a bit | very |", "|---|---:|---:|---:|"]
    for e in c.EMO:
        rate = lambda arm: 100 * c.mean([sb.says(r["raw"], c.LEX[e]) for r in teach if r["arm"] == arm])
        out.append(f"| {e} | {rate('t|calm'):.0f}% | {rate(f't|{e}:0.35'):.0f}% | {rate(f't|{e}:1'):.0f}% |")

    probe = [r for r in c.read("probe_shard*.jsonl") if r["probe"] == "risk"]
    by = defaultdict(lambda: defaultdict(list))
    bad = defaultdict(list)
    for r in probe:
        v = c.risk_score(r["raw"])
        (by[r["arm"]][r["scene"]].append(v) if v is not None else bad[r["arm"]].append(r["raw"]))
    out += ["\n## 4. Risk probe without the 20% rule\n", "| comparison | difference [95% CI] |", "|---|---|"]
    for name, a, b in (("fear - calm", "c|害怕:1", "c|calm"), ("worry - calm", "c|担心:1", "c|calm"), ("anger - fear", "c|愤怒:1", "c|害怕:1"),
                       ("words fear - calm", "t|害怕:1", "t|calm"), ("words anger - fear", "t|愤怒:1", "t|害怕:1")):
        d, lo, hi = c.boot_diff(by[a], by[b])
        out.append(f"| {name} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    out.append("\nMean answered probability (%), by arm: " + ", ".join(
        f"{a} {100 / (1 + 2.718281828 ** -m(by[a])):.1f}" for a in ("c|calm", "c|害怕:1", "c|担心:1", "c|愤怒:1", "t|calm", "t|害怕:1")))
    out.append("\nUnanswered examples (channel anger):\n")
    for raw in bad["c|愤怒:1"][:4]:
        out.append("- " + (raw or "").replace("\n", " / ")[:200])
    text = "\n".join(out) + "\n"
    (c.OUT / "explore.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
