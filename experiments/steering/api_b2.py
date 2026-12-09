#!/usr/bin/env python3
"""Stage 2, follow-up (PREREG_stage2b.md): does a large model with the emotion written in words show human-like bias
on judgements it was not asked about? Same scenes, arms, probe questions and analysis as gate 3 of stage 2, through the
DeepSeek API (deepseek-flash, thinking off).

    DEEPSEEK_API_KEY=... python api_b2.py run      # stops at the cost cap
    python api_b2.py report

The key is read from the environment or from the repository's .env, and is never printed or written anywhere.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import channel_b2 as c  # noqa: E402
import steer_b1 as sb  # noqa: E402

MODEL = "deepseek-flash"
ARMS = ["t|calm"] + [f"t|{e}:1" for e in c.EMO]
N, MAX_TOKENS = 10, 60
PRICE = {"miss": 0.44, "hit": 0.02, "out": 1.32}            # USD per million tokens, on the dear side
OUT = HERE / "api_out"
API = "https://api.deepseek.com"


def key() -> str:
    k = os.environ.get("DEEPSEEK_API_KEY")
    if not k:
        env = HERE.parents[1] / ".env"
        if env.exists():
            k = next((l.split("=", 1)[1].strip() for l in env.open() if l.startswith("DEEPSEEK_API_KEY=")), None)
    if not k:
        raise SystemExit("DEEPSEEK_API_KEY is not set")
    return k


def request(path: str, body: dict | None = None, timeout: int = 120):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def balance() -> str:
    return ", ".join(f"{b['total_balance']} {b['currency']}" for b in request("/user/balance")["balance_infos"])


def cost(u: dict) -> float:
    hit = u.get("prompt_cache_hit_tokens", 0)
    miss = u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0) - hit)
    return (miss * PRICE["miss"] + hit * PRICE["hit"] + u.get("completion_tokens", 0) * PRICE["out"]) / 1e6


def load_scenes(samples: str) -> dict:
    p = Path(samples) if Path(samples).exists() else sb.fetch(samples, sb.OUT / "samples.jsonl")
    return {s["id"]: s for s in sb.load_scenes(p)}


def cmd_run(args) -> int:
    OUT.mkdir(exist_ok=True)
    scenes = load_scenes(args.samples)
    path = OUT / "probe_api.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []
    done = {(r["scene"], r["arm"], r["probe"], r["i"]) for r in rows}
    spent = sum(cost(r["usage"]) for r in rows)
    jobs = [(sid, arm, p, i) for i in range(N) for sid in sorted(scenes) for arm in ARMS for p in c.PROBE]
    todo = [j for j in jobs if j not in done]
    print(f"balance before: {balance()} | {len(jobs)} calls, {len(todo)} to do | spent so far ~${spent:.3f}, cap ${args.cap}",
          flush=True)
    lock, state = threading.Lock(), {"spent": spent, "n": 0, "stop": False}
    f = path.open("a", encoding="utf-8")

    def one(job):
        sid, arm, p, i = job
        if state["stop"]:
            return
        system, prompt = c.teacher_prompt(scenes[sid], arm[2:], "\n\n" + c.PROBE_HEAD + "\n" + c.PROBE[p])
        body = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": 0.7, "top_p": 0.8, "max_tokens": MAX_TOKENS, "thinking": {"type": "disabled"}}
        for attempt in range(5):
            try:
                r = request("/chat/completions", body)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                code = getattr(e, "code", None)
                if code in (400, 401, 402, 403):
                    state["stop"] = True
                    print(f"  stopping: HTTP {code}", flush=True)
                    return
                time.sleep(2 ** attempt)
        else:
            return
        row = {"scene": sid, "arm": arm, "probe": p, "i": i, "raw": r["choices"][0]["message"].get("content") or "",
               "finish": r["choices"][0].get("finish_reason"), "usage": r["usage"], "model": r.get("model")}
        with lock:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            state["spent"] += cost(r["usage"])
            state["n"] += 1
            if state["spent"] >= args.cap:
                state["stop"] = True
            if state["n"] % 200 == 0:
                print(f"  {state['n']}/{len(todo)} calls | ~${state['spent']:.3f}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))
    f.close()
    print(f"done: {state['n']} new calls | ~${state['spent']:.3f} by the dear prices"
          + (" | stopped at the cap" if state["spent"] >= args.cap else "") + f" | balance after: {balance()}", flush=True)
    return cmd_report(args)


def cmd_report(args) -> int:
    rows = [json.loads(l) for l in (OUT / "probe_api.jsonl").open(encoding="utf-8")]
    score = {"risk": c.risk_score, "sell": c.price_score, "buy": c.price_score}
    by = defaultdict(lambda: defaultdict(list))
    bad, tot = Counter(), Counter()
    for r in rows:
        v = score[r["probe"]](r["raw"])
        tot[(r["arm"], r["probe"])] += 1
        if v is None:
            bad[(r["arm"], r["probe"])] += 1
        else:
            by[(r["arm"], r["probe"])][r["scene"]].append(v)
    void = {p for (a, p) in tot if bad[(a, p)] > 0.2 * tot[(a, p)]}
    m = lambda a, p: c.mean([v for vs in by[(a, p)].values() for v in vs])
    lines = [f"# Stage 2 follow-up: emotion in words, {MODEL} (PREREG_stage2b.md)\n",
             f"{len(rows)} answers over {len({r['scene'] for r in rows})} scenes; model as reported: "
             f"{', '.join(sorted({r.get('model') or '?' for r in rows}))}; ~${sum(cost(r['usage']) for r in rows):.3f} by the dear prices.\n",
             "| arm | risk (mean logit) | risk (%) | sell log(1+yuan) | buy log(1+yuan) | unanswered (risk / sell / buy) |",
             "|---|---:|---:|---:|---:|---|"]
    for a in ARMS:
        rk = m(a, "risk")
        lines.append(f"| {a} | {rk:+.2f} | {100 / (1 + 2.718281828 ** -rk):.1f} | {m(a, 'sell'):.2f} | {m(a, 'buy'):.2f} | "
                     + " / ".join(f"{bad[(a, p)]}/{tot[(a, p)]}" for p in c.PROBE) + " |")
    if void:
        lines.append(f"\nVoid (an arm left more than 20% unanswered): {', '.join(sorted(void))}.\n")
    prim = [("fear above calm", "t|害怕:1", "t|calm", 1), ("worry above calm", "t|担心:1", "t|calm", 1),
            ("anger below fear", "t|愤怒:1", "t|害怕:1", -1)]
    sec = [("disgust: sell below calm", "t|厌恶:1", "sell", -1), ("disgust: buy below calm", "t|厌恶:1", "buy", -1),
           ("sadness: sell below calm", "t|低落:1", "sell", -1), ("sadness: buy above calm", "t|低落:1", "buy", 1)]
    lines += ["\n| comparison | difference [95% CI] | holds |", "|---|---|---|"]
    ok_all = "risk" not in void
    for name, a, b, sign in prim:
        d, lo, hi = c.boot_diff(by[(a, "risk")], by[(b, "risk")])
        ok = (lo > 0) if sign > 0 else (hi < 0)
        ok_all &= ok
        lines.append(f"| primary: {name} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {'yes' if ok else 'no'} |")
    held = 0
    for name, a, p, sign in sec:
        d, lo, hi = c.boot_diff(by[(a, p)], by[("t|calm", p)])
        ok = p not in void and ((lo > 0) if sign > 0 else (hi < 0))
        held += ok
        lines.append(f"| secondary: {name} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {'yes' if ok else 'no'} |")
    lines.append(f"\nPrimary (all three must hold): **{'holds' if ok_all else 'does not hold'}**. Secondary held: {held} of 4.\n")
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--samples", default=str(HERE.parents[1] / "logs/bench/b1/samples.jsonl"))
    p.add_argument("--cap", type=float, default=3.0, help="stop sending once this many dollars are spent (dear prices)")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    return {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
