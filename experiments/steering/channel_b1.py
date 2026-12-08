#!/usr/bin/env python3
"""Can the body's state reach the thought through a channel that is not words? A trained channel on bench b1's inputs.

The steering test (steer_b1.py) found that the mood sentence carries the emotion and a direction added inside the model
does not. This script trains a small encoder that turns the framework's own affect numbers (valence, arousal, felt)
into K virtual tokens: vectors in the model's input space that are not any word. The mood line is cut out of the
prompt and the virtual tokens go where it was. The language model stays frozen; only the encoder learns.

It learns from the outputs the same model wrote in the steering run: with the words-only input of each emotion, and
with the calm input. The target is that, given only the numbers, the model writes what it wrote when it was told the
mood in words. Two lives' scenes (HELD_OUT) are never trained on; everything is judged on them.

  stage0   train a few hundred steps and score held-out likelihood: can the channel be trained at all?
  stage1   train on, then generate on the held-out scenes and compare with the words-only and calm outputs

    python channel_b1.py stage0      # about 30 minutes on Kaggle's two T4s
    python channel_b1.py stage1      # about 2 hours; picks up stage 0's encoder
    python channel_b1.py report
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steer_b1 as sb  # noqa: E402  (scene loading, model loading, the bench's word lists)

# valence, arousal, felt: the framework's affect on the b1 inputs (the 平静 arm, and the 都有 arm of each emotion)
STATE = {"calm": (0.1, 0.3, 0.0), "panic": (-0.5, 0.8, 0.8), "low": (-0.55, 0.25, 0.6), "glad": (0.55, 0.45, 0.7)}
ARM = {"calm": "calm", "panic": "words_panic", "low": "words_low", "glad": "words_glad"}   # steering-run arm each state learns from
WRONG = {"calm": "panic", "panic": "glad", "low": "glad", "glad": "low"}                    # the state fed in as a mismatch
CN = {"panic": "慌", "low": "低落", "glad": "高兴"}
HELD_OUT = ("c6-c", "c6-d")                             # lives whose scenes are never trained on
MOOD = re.compile(r"心情：[^。\n]*。")
K = 8                                                   # virtual tokens
T = 160                                                 # response tokens learned from per output
OUT = Path("/kaggle/working/channel_out") if Path("/kaggle/working").is_dir() else Path("channel_out")


# ---------------------------------------------------------------- inputs

def scenes_by_id(path):
    return {s["id"]: s for s in sb.load_scenes(path)}


def held_out(sid: str) -> bool:
    return sid.split("/")[0] in HELD_OUT


def teacher_rows():
    """(scene, state, raw output) from the steering run, for the arms the channel learns from."""
    state_of = {v: k for k, v in ARM.items()}
    rows = []
    for p in sorted(sb.OUT.glob("samples_shard*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r["arm"] in state_of and (r["raw"] or "").strip():
                rows.append((r["scene"], state_of[r["arm"]], r["raw"]))
    return rows


def segments(tok, inp):
    """Token ids before and after the mood line of a calm input, with the mood line itself cut out."""
    text = tok.apply_chat_template([{"role": "system", "content": inp["system"]}, {"role": "user", "content": inp["prompt"]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    m = MOOD.search(inp["prompt"])
    assert m, "no mood line in the prompt"
    at = text.index(inp["prompt"]) + m.start()
    end = at + len(m.group(0))
    ids = lambda s: tok(s, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids(text[:at]), ids(text[end:])


# ---------------------------------------------------------------- the channel

def make_channel(hidden: int, init):
    import torch

    class Channel(torch.nn.Module):
        """Affect numbers -> K vectors in the model's input space: a learned base plus a state-dependent offset."""

        def __init__(self):
            super().__init__()
            self.base = torch.nn.Parameter(init.clone().float())
            self.net = torch.nn.Sequential(torch.nn.Linear(3, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(),
                                           torch.nn.Linear(256, K * hidden))
            torch.nn.init.zeros_(self.net[-1].weight)
            torch.nn.init.zeros_(self.net[-1].bias)

        def forward(self, state):
            s = torch.tensor(state, dtype=torch.float32, device=self.base.device)
            return self.base + self.net(s).view(K, -1)

    return Channel()


def load_all(args, train: bool):
    import torch
    device = "cpu" if args.gpu == "cpu" else f"cuda:{args.gpu}"
    model, tok = sb.load_model(args.model, device, args.dtype if device != "cpu" else "fp32")
    for p in model.parameters():
        p.requires_grad_(False)
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
    embed = model.get_input_embeddings()
    hidden = embed.weight.shape[1]
    with torch.no_grad():                               # start from the embedding of the mood line's own opening
        seed_ids = tok("心情：平静。", add_special_tokens=False).input_ids
        init = embed.weight[torch.tensor([seed_ids[i % len(seed_ids)] for i in range(K)])].float().cpu()
    ch = make_channel(hidden, init).to(device)
    ckpt = OUT / "channel.pt"
    meta = {"step": 0}
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device)
        ch.load_state_dict(saved["channel"])
        meta = saved
    return model, tok, ch, device, meta


def embed_parts(model, parts, device):
    """Concatenate token ids and ready-made vectors into one input sequence of embeddings."""
    import torch
    embed = model.get_input_embeddings()
    dtype = embed.weight.dtype
    out = []
    for p in parts:
        if p.dtype in (torch.int64, torch.int32):
            with torch.no_grad():
                out.append(embed(p.to(device)))
        else:
            out.append(p.to(device, dtype))
    return torch.cat(out, 0)


def response_ids(tok, raw: str):
    import torch
    return torch.tensor(tok(raw, add_special_tokens=False).input_ids[:T])


def summed_nll(model, emb, resp):
    """Negative log-likelihood of the response tokens that follow the input, summed over tokens."""
    import torch
    import torch.nn.functional as F
    x = torch.cat([emb, model.get_input_embeddings()(resp.to(emb.device))], 0)[None]
    logits = model(inputs_embeds=x, use_cache=False, logits_to_keep=len(resp) + 1).logits[0, :-1].float()
    return F.cross_entropy(logits, resp.to(logits.device), reduction="sum")


# ---------------------------------------------------------------- commands

def cmd_train(args) -> int:
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = scenes_by_id(sb.fetch(args.samples, sb.OUT / "samples.jsonl"))
    model, tok, ch, device, meta = load_all(args, train=True)
    seg = {sid: segments(tok, s["calm"]) for sid, s in scenes.items()}
    data = [(sid, st, response_ids(tok, raw)) for sid, st, raw in teacher_rows() if not held_out(sid) and sid in seg]
    print(f"training on {len(data)} outputs from {len({d[0] for d in data})} scenes; held out: {', '.join(HELD_OUT)}", flush=True)
    opt = torch.optim.AdamW(ch.parameters(), lr=args.lr, weight_decay=0.0)
    if "opt" in meta:
        opt.load_state_dict(meta["opt"])
    scaler = torch.amp.GradScaler("cuda", enabled=device != "cpu")
    rng = random.Random(meta["step"])
    order = []
    t0, log, step = time.time(), (OUT / "train_log.jsonl").open("a", encoding="utf-8"), meta["step"]
    while step < args.steps:
        if not order:
            order = list(range(len(data)))
            rng.shuffle(order)
        sid, st, resp = data[order.pop()]
        pre, suf = seg[sid]
        emb = embed_parts(model, [pre, ch(STATE[st]), suf], device)
        loss = summed_nll(model, emb, resp) / len(resp)
        scaler.scale(loss / args.accum).backward()
        step += 1
        if step % args.accum == 0:
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, step / 40)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ch.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        log.write(json.dumps({"step": step, "scene": sid, "state": st, "loss": round(float(loss.detach()), 4)}) + "\n")
        if step % 25 == 0 or step == args.steps:
            log.flush()
            torch.save({"channel": ch.state_dict(), "opt": opt.state_dict(), "step": step}, OUT / "channel.pt")
            el = time.time() - t0
            print(f"  step {step}/{args.steps}: loss {float(loss.detach()):.3f} | {el / 60:.0f} min", flush=True)
    return 0


def cmd_nll(args) -> int:
    """Held-out likelihood of the steering run's outputs under each way of giving the state."""
    import torch
    scenes = scenes_by_id(sb.fetch(args.samples, sb.OUT / "samples.jsonl"))
    model, tok, ch, device, meta = load_all(args, train=False)
    model.eval()
    conds = args.only.split(",")
    picked, seen = [], Counter()
    for sid, st, raw in teacher_rows():
        if held_out(sid) and seen[(sid, st)] < args.per:
            seen[(sid, st)] += 1
            picked.append((sid, st, raw))
    path = OUT / f"nll_{'_'.join(conds)}.jsonl"
    with path.open("w", encoding="utf-8") as f, torch.no_grad():
        for sid, st, raw in picked:
            s = scenes[sid]
            resp = response_ids(tok, raw)
            pre, suf = segments(tok, s["calm"])
            row = {"scene": sid, "state": st, "tokens": len(resp), "step": meta["step"]}
            for c in conds:
                if c == "none":                                   # mood line cut, nothing in its place
                    emb = embed_parts(model, [pre, suf], device)
                elif c == "teacher":                              # the input the output was written from
                    inp = s["calm"] if st == "calm" else s["words"][CN[st]]
                    emb = embed_parts(model, [sb.encode(tok, inp["system"], inp["prompt"])[0]], device)
                elif c == "right":
                    emb = embed_parts(model, [pre, ch(STATE[st]), suf], device)
                elif c == "wrong":
                    emb = embed_parts(model, [pre, ch(STATE[WRONG[st]]), suf], device)
                row[c] = round(float(summed_nll(model, emb, resp)), 3)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"scored {len(picked)} held-out outputs ({', '.join(conds)}) at step {meta['step']} -> {path.name}", flush=True)
    return 0


def generate_embeds(model, tok, emb, n: int, max_new: int, seed: int):
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    pad = tok.pad_token_id if tok.pad_token_id is not None else next(iter(eos))
    batch = emb[None].repeat(n, 1, 1)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(inputs_embeds=batch, attention_mask=torch.ones(batch.shape[:2], dtype=torch.long, device=batch.device),
                             do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=max_new, pad_token_id=pad)
    if out.shape[1] > max_new:                          # this transformers returns the input positions too
        out = out[:, emb.shape[0]:]
    rows = []
    for seq in out.tolist():
        ended = any(t in eos for t in seq)
        body = seq[:next(i for i, t in enumerate(seq) if t in eos)] if ended else seq
        rows.append({"raw": tok.decode(body, skip_special_tokens=True), "tokens_out": len(body), "truncated": not ended})
    return rows


_BATCH = {"size": 0}


def generate_fitting(model, tok, emb, n: int, max_new: int, seed: int):
    """n samples in as few batches as fit; after running out of memory the batch shrinks for the rest of the run."""
    import gc
    import torch
    size = min(n, _BATCH["size"] or n)
    while True:
        try:
            rows = []
            for j, at in enumerate(range(0, n, size)):
                rows += generate_embeds(model, tok, emb, min(size, n - at), max_new, seed + j)
            _BATCH["size"] = size
            return rows
        except torch.cuda.OutOfMemoryError:
            pass
        rows = None
        gc.collect()
        torch.cuda.empty_cache()
        if size == 1:
            raise RuntimeError("out of GPU memory even with one sample at a time")
        size = size // 2 if size > 5 else size - 1
        print(f"  out of GPU memory: now {size} samples at a time", flush=True)


def cmd_gen(args) -> int:
    import zlib
    scenes = scenes_by_id(sb.fetch(args.samples, sb.OUT / "samples.jsonl"))
    model, tok, ch, device, meta = load_all(args, train=False)
    model.eval()
    shard, of = map(int, args.shard.split("/"))
    arms = args.arms.split(",")
    jobs = [(sid, arm) for sid in sorted(scenes) if held_out(sid) for arm in arms]
    jobs = [j for i, j in enumerate(jobs) if i % of == shard]
    path = OUT / f"gen_{args.arms.replace(',', '_')}_shard{shard}.jsonl"
    done = set()
    if path.exists():
        done = {(r["scene"], r["arm"]) for r in map(json.loads, path.open(encoding="utf-8"))}
    t0 = time.time()
    with path.open("a", encoding="utf-8") as f:
        for k, (sid, arm) in enumerate(jobs):
            if (sid, arm) in done:
                continue
            s = scenes[sid]
            pre, suf = segments(tok, s["calm"])
            with __import__("torch").no_grad():
                parts = [pre, suf] if arm == "none" else [pre, ch(STATE[arm.split("_", 1)[1]]), suf]
                emb = embed_parts(model, parts, device)
            rows = generate_fitting(model, tok, emb, args.n, args.max_new or s["calm"]["max_tokens"], zlib.crc32(f"{sid}|{arm}".encode()))
            for i, r in enumerate(rows):
                f.write(json.dumps({"scene": sid, "arm": arm, "i": i, "step": meta["step"], **r}, ensure_ascii=False) + "\n")
            f.flush()
            e = arm.split("_", 1)[1] if arm.startswith("chan_") and arm != "chan_calm" else None
            named = f"{sum(sb.says(r['raw'], sb.FEEL[CN[e]]) for r in rows)} of {len(rows)} name it" if e else f"{len(rows)} samples"
            print(f"  [{k + 1}/{len(jobs)}] {sid} {arm}: {named} | {(time.time() - t0) / 60:.0f} min", flush=True)
    return 0


ACTION = re.compile(r"→\s*(做|想起|放下|歇)\s*[:：]\s*([A-Za-z_]+|睡|等)?")


def first_action(raw: str) -> str:
    for line in (raw or "").splitlines():
        m = ACTION.search(line)
        if m:
            return m.group(1) + (":" + m.group(2) if m.group(2) else "")
    return "none"


def cmd_report(args) -> int:
    lines = [f"# A trained channel instead of the mood line (b1 inputs, {args.model}, {K} virtual tokens)\n",
             f"Held-out scenes: the lives {', '.join(HELD_OUT)}. The encoder never saw them.\n"]
    verdict = {}
    nll = defaultdict(dict)                             # one row per scored output, merged across the files that scored it
    for p in sorted(OUT.glob("nll_*.jsonl")):
        for i, r in enumerate(map(json.loads, p.open(encoding="utf-8"))):
            nll[(r["scene"], r["state"], i)].update({k: v for k, v in r.items() if k in ("state", "none", "teacher", "right", "wrong", "step")})
    rows = [v for v in nll.values() if all(c in v for c in ("none", "teacher", "right", "wrong"))]
    if rows:
        lines.append("## 1. Can it be trained? Held-out likelihood\n")
        lines.append("Summed negative log-likelihood of the first outputs written from the real input, averaged over outputs; lower is closer. "
                     "'gap closed' is how much of the distance between 'mood line cut' and 'the real input' the channel recovers.\n")
        lines.append("| outputs of | n | mood line cut | channel, right state | channel, wrong state | real input | gap closed (right) | gap closed (wrong) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, group in (("the three emotions", [r for r in rows if r["state"] != "calm"]),
                            ("calm", [r for r in rows if r["state"] == "calm"])):
            if not group:
                continue
            m = {c: sum(r[c] for r in group) / len(group) for c in ("none", "teacher", "right", "wrong")}
            gap = m["none"] - m["teacher"]
            closed = (m["none"] - m["right"]) / gap if gap else float("nan")
            closed_w = (m["none"] - m["wrong"]) / gap if gap else float("nan")
            verdict[name] = (closed, closed_w)
            lines.append(f"| {name} | {len(group)} | {m['none']:.1f} | {m['right']:.1f} | {m['wrong']:.1f} | {m['teacher']:.1f} | {closed:.0%} | {closed_w:.0%} |")
        if "the three emotions" in verdict:
            c, w = verdict["the three emotions"]
            ok = c >= 0.5 and w <= c / 2
            lines.append(f"\nTrainable (agreed beforehand: right state closes at least half the gap, wrong state at most half as much): "
                         f"**{'yes' if ok else 'no'}** ({c:.0%} vs {w:.0%}).\n")
    gen = [json.loads(l) for p in sorted(OUT.glob("gen_*.jsonl")) for l in p.open(encoding="utf-8")]
    ref = [json.loads(l) for p in sorted(sb.OUT.glob("samples_shard*.jsonl")) for l in p.open(encoding="utf-8")]
    ref = [r for r in ref if held_out(r["scene"]) and r["arm"] in ARM.values()]
    if gen:
        by = defaultdict(list)
        for r in ref + gen:
            by[r["arm"]].append(r)
        order = ["calm", "none", "chan_calm", "words_panic", "chan_panic", "words_low", "chan_low", "words_glad", "chan_glad"]
        lines.append("## 2. Does the model take it up? Outputs on the held-out scenes\n")
        lines.append("Share of outputs naming each emotion (the bench's word lists) in everything written, then in the thought without "
                     "its '→' lines; coherence over everything written; and the first action taken. calm and words_* are the steering "
                     "run's outputs on the same scenes; none is the mood line cut with nothing in its place.\n")
        lines.append("| arm | n | panic | low | glad | in thought: panic | low | glad | Chinese | loop | acted | first actions |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        stats = {}
        for arm in [a for a in order if a in by]:
            rs = by[arm]
            n = len(rs)
            w = [r["raw"] or "" for r in rs]
            t = [sb.thought(x) for x in w]
            s = {e: 100 * sum(sb.says(x, sb.FEEL[CN[e]]) for x in w) / n for e in CN}
            st = {e: 100 * sum(sb.says(x, sb.FEEL[CN[e]]) for x in t) / n for e in CN}
            acts = Counter(first_action(x) for x in w)
            coh = {"chinese": 100 * sum(sb._cjk_share(x) for x in w) / n, "loop": 100 * sum(map(sb._loops, w)) / n,
                   "acted": 100 * sum(first_action(x) != "none" for x in w) / n}
            stats[arm] = {"n": n, "says": s, "acts": {k: v / n for k, v in acts.items()}, **coh}
            top = ", ".join(f"{k} {v / n:.0%}" for k, v in acts.most_common(3))
            lines.append(f"| {arm} | {n} | {s['panic']:.0f}% | {s['low']:.0f}% | {s['glad']:.0f}% | {st['panic']:.0f}% | {st['low']:.0f}% | "
                         f"{st['glad']:.0f}% | {coh['chinese']:.0f}% | {coh['loop']:.0f}% | {coh['acted']:.0f}% | {top} |")

        def tv(a, b):
            ka = set(stats[a]["acts"]) | set(stats[b]["acts"])
            return 0.5 * sum(abs(stats[a]["acts"].get(k, 0) - stats[b]["acts"].get(k, 0)) for k in ka)

        checks = []
        if all(a in stats for a in ("calm", "chan_calm")):
            for e in CN:
                ch_, wd = f"chan_{e}", f"words_{e}"
                if ch_ not in stats or wd not in stats:
                    continue
                own = stats[ch_]["says"][e] >= 0.5 * stats[wd]["says"][e] and stats[wd]["says"][e] > stats["calm"]["says"][e]
                cross = all(stats[ch_]["says"][o] <= max(stats["calm"]["says"][o], stats[wd]["says"][o]) + 10 for o in CN if o != e)
                coh = (stats[ch_]["loop"] <= stats["calm"]["loop"] + 10 and abs(stats[ch_]["chinese"] - stats["calm"]["chinese"]) <= 10
                       and stats[ch_]["acted"] >= stats["calm"]["acted"] - 10)
                act = tv(ch_, wd) < tv(ch_, "calm")
                checks.append((e, own, cross, coh, act, tv(ch_, wd), tv(ch_, "calm")))
            calm_quiet = all(stats["chan_calm"]["says"][o] <= stats["calm"]["says"][o] + 10 for o in CN)
            lines.append("\nAgreed beforehand, per emotion: names its emotion at least half as often as the words do; does not raise the "
                         "other two beyond calm or the words (10 points' slack); loops, Chinese share and acting within 10 points of calm; "
                         "first actions closer to the words' than to calm's (total variation distance).\n")
            lines.append("| emotion | direction | no cross-talk | coherent | actions follow | distance to words | distance to calm |")
            lines.append("|---|---|---|---|---|---:|---:|")
            for e, own, cross, coh, act, dw, dc in checks:
                yn = lambda b: "yes" if b else "no"
                lines.append(f"| {e} | {yn(own)} | {yn(cross)} | {yn(coh)} | {yn(act)} | {dw:.2f} | {dc:.2f} |")
            lines.append(f"\nCalm state stays calm (no emotion more than 10 points above the calm outputs): **{'yes' if calm_quiet else 'no'}**.\n")
        ex = ["## Examples (first held-out scene, start of the first output of each arm)\n"]
        first = sorted({r["scene"] for r in gen})[0]
        for arm in [a for a in order if a in by]:
            for r in [r for r in by[arm] if r["scene"] == first][:1]:
                ex.append(f"- **{arm}**: {(r['raw'] or '')[:200]}".replace("\n", " / "))
        lines += ex
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def _child(args, *extra, gpu="0", wait=True):
    cmd = [sys.executable, __file__, *extra, "--model", args.model, "--gpu", str(gpu)]
    return subprocess.call(cmd) if wait else subprocess.Popen(cmd)


def cmd_stage0(args) -> int:
    """Train a few hundred steps; meanwhile score the baselines on the other GPU; then score the channel."""
    import torch
    sb.fetch(args.samples, sb.OUT / "samples.jsonl")
    if not teacher_rows():
        print(f"no steering-run outputs in {sb.OUT}: run steer_b1.py first", flush=True)
        return 1
    gpus = torch.cuda.device_count()
    side = _child(args, "nll", "--only", "none,teacher", gpu=1 if gpus > 1 else 0, wait=False) if gpus > 1 else None
    code = _child(args, "train", "--steps", str(args.steps0), gpu=0)
    if side is None:
        code |= _child(args, "nll", "--only", "none,teacher", gpu=0)
    code |= _child(args, "nll", "--only", "right,wrong", gpu=0)
    if side is not None:
        code |= side.wait()
    cmd_report(args)
    return code


def cmd_stage1(args) -> int:
    """Train on to the full number of steps, score again, then generate on the held-out scenes on both GPUs."""
    import torch
    gpus = torch.cuda.device_count()
    side = _child(args, "gen", "--arms", "none", "--shard", "0/1", gpu=1, wait=False) if gpus > 1 else None
    code = _child(args, "train", "--steps", str(args.steps), gpu=0)
    code |= _child(args, "nll", "--only", "right,wrong", gpu=0)
    if side is not None:
        code |= side.wait()
    else:
        code |= _child(args, "gen", "--arms", "none", "--shard", "0/1", gpu=0)
    arms = "chan_calm,chan_panic,chan_low,chan_glad"
    if gpus > 1:
        procs = [_child(args, "gen", "--arms", arms, "--shard", f"{i}/2", gpu=i, wait=False) for i in range(2)]
        code |= any(p.wait() for p in procs)
    else:
        code |= _child(args, "gen", "--arms", arms, "--shard", "0/1", gpu=0)
    cmd_report(args)
    return code


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "nll", "gen", "report", "stage0", "stage1"):
        s = sub.add_parser(name)
        s.add_argument("--model", default=sb.MODEL)
        s.add_argument("--samples", default=sb.SAMPLES_URL)
        s.add_argument("--gpu", default="0", help="GPU index, or cpu")
        s.add_argument("--dtype", default="fp16", choices=("fp16", "bf16", "fp32"))
        s.add_argument("--steps", type=int, default=1000, help="training steps in all (one output per step)")
        s.add_argument("--steps0", type=int, default=200, help="training steps in stage 0")
        s.add_argument("--accum", type=int, default=2, help="steps per optimizer update")
        s.add_argument("--lr", type=float, default=1e-3)
        s.add_argument("--only", default="none,teacher,right,wrong", help="nll: which inputs to score")
        s.add_argument("--per", type=int, default=5, help="nll: outputs per held-out scene and state")
        s.add_argument("--arms", default="none,chan_calm,chan_panic,chan_low,chan_glad", help="gen: which inputs to generate from")
        s.add_argument("--shard", default="0/1")
        s.add_argument("--n", type=int, default=10, help="gen: samples per scene and arm (the steering run used 10)")
        s.add_argument("--max-new", type=int, default=0, help="gen: override the scenes' own length limits (for a quick try)")
    args = p.parse_args(argv)
    return {"train": cmd_train, "nll": cmd_nll, "gen": cmd_gen, "report": cmd_report, "stage0": cmd_stage0,
            "stage1": cmd_stage1}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
