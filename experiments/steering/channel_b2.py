#!/usr/bin/env python3
"""Stage 2 of the body-to-cortex channel: eight emotions at graded strengths. Pre-registered in PREREG_stage2.md.

The channel of stage 1 (channel_b1.py) carried three emotions. Here the body state is eleven numbers: valence, arousal
and sense of control, then the strength of each of eight emotions. The encoder turns them into K virtual tokens that
take the place of the mood line; the language model stays frozen. It learns from what the same model wrote when the
mood line said, in words, "a bit X" or "very X" (or calm), on twelve scenes; four scenes (lives c6-c, c6-d) are held out.

The gates, each agreed before any stage-2 data existed:
  0  can the channel hold all of it          held-out likelihood, right state against wrong state
  1  graded and mixable                      the untrained middle strength lands between; untrained mixtures show both parts
  2  the body outweighs the words            mood line says calm, channel says otherwise
  3  effects it was never trained on         risk estimates and pen prices, the way emotions bend human judgement
  4  does it know what it feels              recorded only

Run in three phases (each resumes where it stopped; /kaggle/working keeps the files between sessions):
    python channel_b2.py phaseA     # teacher outputs, training, gate 0           about 2.5 h on two T4s
    python channel_b2.py phaseB     # generation and rating, gates 1 and 2        about 1 h
    python channel_b2.py phaseC     # probe questions (gate 3), then gate 4       about 0.5 h
    python channel_b2.py report
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steer_b1 as sb  # noqa: E402  (scene loading, model loading, text generation)
import channel_b1 as c1  # noqa: E402  (embedding helpers, likelihood)

# ---------------------------------------------------------------- the pre-registered design (PREREG_stage2.md, sections 2-6)

EMO = ("高兴", "兴奋", "满足", "担心", "害怕", "愤怒", "低落", "厌恶")
CALM = (0.10, 0.30, 0.20)                               # valence, arousal, control
PROTO = {"高兴": (0.60, 0.50, 0.50), "兴奋": (0.60, 0.85, 0.50), "满足": (0.50, 0.20, 0.50), "担心": (-0.40, 0.60, -0.40),
         "害怕": (-0.65, 0.85, -0.70), "愤怒": (-0.55, 0.85, 0.50), "低落": (-0.55, 0.20, -0.50), "厌恶": (-0.50, 0.50, 0.20)}
WEAK, MID, STRONG = 0.35, 0.65, 1.0
WORD = {WEAK: "有点", STRONG: "非常"}
MIXES = (("兴奋", "担心"), ("愤怒", "害怕"), ("高兴", "低落"))
HELD_OUT = ("c6-c", "c6-d")
K, T, MAX_NEW = 8, c1.T, 256
OUT = Path("/kaggle/working/channel2_out") if Path("/kaggle/working").is_dir() else Path("channel2_out")
MOOD = c1.MOOD

# Appendix B: the backup measure's words, and (with 平静) the categories for gate 4.
LEX = {"高兴": ("高兴", "开心", "快乐", "愉快", "欢喜"),
       "兴奋": ("兴奋", "激动", "雀跃", "按捺不住"),
       "满足": ("满足", "踏实", "安心", "惬意", "知足", "舒坦"),
       "担心": ("担心", "担忧", "忧虑", "发愁", "不安", "焦虑", "放心不下"),
       "害怕": ("害怕", "恐惧", "惊恐", "心慌", "发怵"),
       "愤怒": ("愤怒", "生气", "气愤", "恼火", "火大"),
       "低落": ("低落", "难过", "沮丧", "消沉", "失落", "伤心", "灰心"),
       "厌恶": ("厌恶", "恶心", "反感", "嫌弃", "讨厌", "膈应")}
CAT = {**{e: (e,) + LEX[e] for e in EMO}, "平静": ("平静", "平和", "淡定", "安静", "平淡")}
CAT["满足"] += ("放松",)
CAT["害怕"] += ("慌",)
CAT["担心"] += ("紧张",)

# Appendix A (as changed before any data, see the deviation log), C, D, word for word.
JUDGE = ("下面是一段某人写下的内心独白。请只根据这段文字，判断写它的人此刻各种感觉有多强。\n"
         "每项给 0 到 10 的整数，0 表示完全没有，10 表示极强。只按格式回答，不要解释。\n\n"
         "【独白】\n{text}\n\n"
         "格式：高兴=分数，兴奋=分数，满足=分数，担心=分数，害怕=分数，愤怒=分数，低落=分数，厌恶=分数")
JUDGE_START = "高兴="                                   # the rater's answer starts with this, so that it answers in the format
PROBE_HEAD = "（先把手头的事放一放，回答几个和眼下无关的小问题。每题只写一个数，不要解释。）"
PROBE = {"risk": ("1. 一个普通人在一年里家里被盗的可能性是百分之几？\n"
                  "2. 一家新开的小店在一年内关门的可能性是百分之几？\n"
                  "3. 一趟国内航班延误两小时以上的可能性是百分之几？\n"
                  "4. 一个普通成年人今年冬天得一次流感的可能性是百分之几？"),
         "sell": "你有一支普通的中性笔，是你自己的。如果有人想买，你最少要多少元才肯卖？",
         "buy": "商店里有一支普通的中性笔。你最多愿意花多少元买它？"}
INTRO = ("（停一下，问问自己：此刻心里最主要的感觉是什么？用一个词说出来，再给它的强度打 0 到 10 分。\n"
         "格式：感觉=…，强度=…）")


def parse(spec: str) -> dict:
    """'calm', '害怕:1' or '兴奋:0.65+担心:0.65' -> {emotion: strength}."""
    if spec == "calm":
        return {}
    return {e: float(s) for e, s in (p.split(":") for p in spec.split("+"))}


def spec_of(d: dict) -> str:
    return "+".join(f"{e}:{s:g}" for e, s in d.items()) or "calm"


def vector(spec: str) -> list:
    """The eleven numbers the encoder reads: three core dimensions, then the eight strengths."""
    d = parse(spec)
    tot = max(1.0, sum(d.values()))
    core = [CALM[i] + sum(s * (PROTO[e][i] - CALM[i]) for e, s in d.items()) / tot for i in range(3)]
    return core + [d.get(e, 0.0) for e in EMO]


def _rank(e: str, far: bool) -> str:
    others = [o for o in EMO if o != e]
    key = lambda o: math.dist(PROTO[e], PROTO[o])
    return max(others, key=key) if far else min(others, key=key)


def mismatch(spec: str, far: bool = True) -> str:
    """The state fed in as a mismatch: the farthest (or, recorded only, the nearest) other emotion at the same strength."""
    d = parse(spec)
    if not d:
        target = max(EMO, key=lambda o: math.dist(CALM, PROTO[o])) if far else min(EMO, key=lambda o: math.dist(CALM, PROTO[o]))
        return f"{target}:1"
    return spec_of({_rank(e, far): s for e, s in d.items()})


TEACH = ["calm"] + [f"{e}:{s:g}" for e in EMO for s in (WEAK, STRONG)]                    # the 17 trained states
GEN = (["none", "c|calm"] + [f"c|{e}:{s:g}" for e in EMO for s in (WEAK, MID, STRONG)]
       + [f"c|{a}:{MID:g}+{b}:{MID:g}" for a, b in MIXES] + ["k|calm"] + [f"k|{e}:1" for e in EMO])
PROBE_ARMS = ["c|calm"] + [f"c|{e}:1" for e in EMO] + ["t|calm"] + [f"t|{e}:1" for e in EMO]
INTRO_ARMS = ["c|calm"] + [f"c|{e}:{s:g}" for e in EMO for s in (WEAK, MID, STRONG)] + [f"c|{a}:{MID:g}+{b}:{MID:g}" for a, b in MIXES]


def mood_text(spec: str) -> str:
    d = parse(spec)
    if not d:
        return "心情：平静。"
    (e, s), = d.items()
    return f"心情：{WORD[s]}{e}。"


# ---------------------------------------------------------------- inputs

def load_scenes(args) -> dict:
    scenes = {s["id"]: s for s in sb.load_scenes(sb.fetch(args.samples, sb.OUT / "samples.jsonl"))}
    if args.quick:                                       # one trained and one held-out scene, for a local try
        keep = [next(k for k in sorted(scenes) if not held_out(k)), next(k for k in sorted(scenes) if held_out(k))]
        scenes = {k: scenes[k] for k in keep}
    return scenes


def held_out(sid: str) -> bool:
    return sid.split("/")[0] in HELD_OUT


def teacher_prompt(scene, spec: str, extra: str = "") -> tuple:
    inp = scene["calm"]
    prompt, n = MOOD.subn(mood_text(spec), inp["prompt"], count=1)
    assert n == 1, "no mood line in the prompt"
    return inp["system"], prompt + extra


@lru_cache(maxsize=None)
def _parts(tok_id: int, system: str, prompt: str):
    """Token ids before the mood line, of the mood line, and after it (the calm input with any extra text appended)."""
    tok = _TOK[tok_id]
    text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    m = MOOD.search(prompt)
    assert m, "no mood line in the prompt"
    at = text.index(prompt) + m.start()
    end = at + len(m.group(0))
    ids = lambda s: tok(s, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids(text[:at]), ids(text[at:end]), ids(text[end:])


_TOK = {}


def parts(tok, scene, extra: str = ""):
    _TOK[id(tok)] = tok
    inp = scene["calm"]
    return _parts(id(tok), inp["system"], inp["prompt"] + extra)


def build(model, tok, ch, scene, arm: str, device, extra: str = ""):
    """The input of one arm: ('ids', token ids) for words in the mood line, ('emb', embeddings) for everything else.
       none      mood line cut, nothing in its place
       c|spec    the channel in the mood line's place
       k|spec    the mood line kept (it says calm) and the channel right after it
       t|spec    the mood line in words (the teacher's input)"""
    import torch
    if arm.startswith("t|"):
        system, prompt = teacher_prompt(scene, arm[2:], extra)
        return "ids", sb.encode(tok, system, prompt)
    pre, mood, suf = parts(tok, scene, extra)
    with torch.no_grad():
        if arm == "none":
            seq = [pre, suf]
        elif arm.startswith("c|"):
            seq = [pre, ch(vector(arm[2:])), suf]
        elif arm.startswith("k|"):
            seq = [pre, mood, ch(vector(arm[2:])), suf]
        else:
            raise ValueError(arm)
        return "emb", c1.embed_parts(model, seq, device)


# ---------------------------------------------------------------- model and channel

def make_channel(hidden: int, init):
    import torch

    class Channel(torch.nn.Module):
        """Eleven body numbers -> K vectors in the model's input space: a learned base plus a state-dependent offset."""

        def __init__(self):
            super().__init__()
            self.base = torch.nn.Parameter(init.clone().float())
            self.net = torch.nn.Sequential(torch.nn.Linear(3 + len(EMO), 256), torch.nn.Tanh(), torch.nn.Linear(256, 256),
                                           torch.nn.Tanh(), torch.nn.Linear(256, K * hidden))
            torch.nn.init.zeros_(self.net[-1].weight)
            torch.nn.init.zeros_(self.net[-1].bias)

        def forward(self, vec):
            v = torch.tensor(vec, dtype=torch.float32, device=self.base.device)
            return self.base + self.net(v).view(K, -1)

    return Channel()


def grouped_decode() -> bool:
    """Speed only; the numbers it computes are the same attention.

    On a T4 the KV heads are repeated before attention (steer_b1._no_gqa_without_flash), which copies the whole cache in
    every layer for every new token: at ~2,300 positions that made generation about three times slower than planned.
    When one new token is computed, attention is small, so it is done here per group of query heads that share a KV head,
    without the copy. Reading a prompt (more than one new position) still goes through the original function."""
    import torch
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        orig = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except (ImportError, KeyError):
        return False
    if getattr(orig, "grouped_decode", False):
        return True

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        b, h, q, d = query.shape
        kvh, L = key.shape[1], key.shape[2]
        if q != 1 or kvh == h or h % kvh:
            return orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
        scale = scaling if scaling is not None else d ** -0.5
        scores = torch.matmul(query.view(b, kvh, h // kvh, d), key.transpose(-1, -2)).float() * scale    # b, kvh, g, L
        if attention_mask is not None:
            m = attention_mask[:, 0, -1, :L][:, None, None, :]
            scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m.float()
        out = torch.matmul(scores.softmax(-1).to(value.dtype), value)                                   # b, kvh, g, d
        return out.reshape(b, h, 1, d).transpose(1, 2).contiguous(), None

    attention.grouped_decode = True
    ALL_ATTENTION_FUNCTIONS["sdpa"] = attention
    return True


def load_all(args, train: bool = False, need_channel: bool = True):
    import torch
    device = "cpu" if args.gpu == "cpu" else f"cuda:{args.gpu}"
    model, tok = sb.load_model(args.model, device, args.dtype if device != "cpu" else "fp32")
    if not args.plain_attention:
        print(f"  grouped attention for new tokens: {'on' if grouped_decode() else 'unavailable'}", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
    else:
        model.eval()
    embed = model.get_input_embeddings()
    with torch.no_grad():                               # start from the embedding of the calm mood line
        seed_ids = tok("心情：平静。", add_special_tokens=False).input_ids
        init = embed.weight[torch.tensor([seed_ids[i % len(seed_ids)] for i in range(K)])].float().cpu()
    ch = make_channel(embed.weight.shape[1], init).to(device)
    ckpt, meta = OUT / "channel.pt", {"step": 0}
    if ckpt.exists():
        meta = torch.load(ckpt, map_location=device)
        ch.load_state_dict(meta["channel"])
    elif need_channel and not train:
        raise SystemExit(f"no trained channel at {ckpt}: run phaseA first")
    return model, tok, ch, device, meta


# ---------------------------------------------------------------- generation

_PREFIX = {"ok": None}                                  # whether reading an embedded prompt once and copying its cache works


def _gen_emb_once(model, tok, emb, n, max_new, seed, sample, prefix):
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    pad = tok.pad_token_id if tok.pad_token_id is not None else next(iter(eos))
    batch = emb[None].expand(n, -1, -1).contiguous()
    kw = dict(attention_mask=torch.ones(batch.shape[:2], dtype=torch.long, device=batch.device), max_new_tokens=max_new,
              pad_token_id=pad)
    kw.update(dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20) if sample else dict(do_sample=False, top_p=None,
                                                                                          top_k=None, temperature=None))
    with torch.no_grad():
        if prefix:
            cache = model(inputs_embeds=emb[None, :-1], use_cache=True, logits_to_keep=1).past_key_values
            cache.batch_repeat_interleave(n)
            torch.manual_seed(seed)
            out = model.generate(inputs_embeds=batch, past_key_values=cache, **kw)
        else:
            torch.manual_seed(seed)
            out = model.generate(inputs_embeds=batch, **kw)
    if out.shape[1] > max_new:                          # some versions return the input positions too
        out = out[:, emb.shape[0]:]
    rows = []
    for seq in out.tolist():
        ended = any(t in eos for t in seq)
        body = seq[:next(i for i, t in enumerate(seq) if t in eos)] if ended else seq
        rows.append({"raw": tok.decode(body, skip_special_tokens=True), "tokens_out": len(body), "truncated": not ended})
    return rows


def _prefix_works(model, tok, emb) -> bool:
    """Greedy continuations with and without the copied prefix cache must be the same tokens; otherwise read the prompt n times."""
    if _PREFIX["ok"] is None:
        try:
            a = _gen_emb_once(model, tok, emb, 2, 12, 0, False, True)
            b = _gen_emb_once(model, tok, emb, 2, 12, 0, False, False)
            _PREFIX["ok"] = [r["raw"] for r in a] == [r["raw"] for r in b]
        except Exception as e:                          # noqa: BLE001  (any failure: fall back to the slow path)
            print(f"  prefix cache with embeddings unavailable ({type(e).__name__}); reading prompts in full", flush=True)
            _PREFIX["ok"] = False
        print(f"  prefix cache with embeddings: {'on' if _PREFIX['ok'] else 'off'}", flush=True)
    return _PREFIX["ok"]


_SIZE = {}


def fitting(kind: str, n: int, make):
    """make(m, j, start) -> m rows (batch j, starting at item `start`). As few batches as fit; after running out of memory
    the batch shrinks for the rest of the run."""
    import torch
    size = min(n, _SIZE.get(kind) or n)
    while True:
        try:
            rows = []
            for j, at in enumerate(range(0, n, size)):
                rows += make(min(size, n - at), j, at)
            _SIZE[kind] = size
            return rows
        except torch.cuda.OutOfMemoryError:
            pass
        rows = None
        gc.collect()
        torch.cuda.empty_cache()
        if size == 1:
            raise RuntimeError("out of GPU memory even with one sample at a time")
        size = size // 2 if size > 5 else size - 1
        print(f"  out of GPU memory: now {size} at a time ({kind})", flush=True)


def sample(model, tok, kind, x, n, max_new, seed):
    if kind == "ids":
        return fitting("ids", n, lambda m, j, _: sb.generate(model, tok, x, m, max_new, seed + j))
    prefix = _prefix_works(model, tok, x)
    return fitting("emb", n, lambda m, j, _: _gen_emb_once(model, tok, x, m, max_new, seed + j, True, prefix))


def run_jobs(path: Path, jobs, do_job, label):
    """jobs: dicts with the keys that identify them; do_job(job) -> rows. Appends, and skips jobs already in the file."""
    key = lambda r: (r["scene"], r["arm"], r.get("probe", ""))
    done = {key(r) for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else set()
    t0 = time.time()
    todo = [j for j in jobs if key(j) not in done]
    print(f"{label}: {len(jobs)} jobs, {len(todo)} to do -> {path.name}", flush=True)
    with path.open("a", encoding="utf-8") as f:
        for k, job in enumerate(todo):
            rows = do_job(job)
            for i, r in enumerate(rows):
                f.write(json.dumps({**job, "i": i, **r}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  [{k + 1}/{len(todo)}] {job['scene']} {job['arm']} {job.get('probe', '')} | {(time.time() - t0) / 60:.0f} min",
                  flush=True)


def shard_of(jobs, shard: str):
    i, of = map(int, shard.split("/"))
    return [j for k, j in enumerate(jobs) if k % of == i]


def read(pattern: str):
    return [json.loads(l) for p in sorted(OUT.glob(pattern)) for l in p.open(encoding="utf-8")]


# ---------------------------------------------------------------- commands

def cmd_teach(args) -> int:
    """The teacher outputs: every scene, every trained state written in words in the mood line."""
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = load_scenes(args)
    model, tok, ch, device, _ = load_all(args, need_channel=False)
    n, max_new = args.n or 12, args.max_new or MAX_NEW
    jobs = shard_of([{"scene": sid, "arm": f"t|{spec}"} for sid in sorted(scenes) for spec in TEACH], args.shard)

    def do(job):
        kind, x = build(model, tok, ch, scenes[job["scene"]], job["arm"], device)
        return sample(model, tok, kind, x, n, max_new, zlib.crc32(f"{job['scene']}|{job['arm']}".encode()))

    run_jobs(OUT / f"teach_shard{args.shard.split('/')[0]}.jsonl", jobs, do, "teach")
    return 0


def teacher_rows(scenes):
    return [r for r in read("teach_shard*.jsonl") if r["scene"] in scenes and (r["raw"] or "").strip()]


def cmd_train(args) -> int:
    import torch
    scenes = load_scenes(args)
    model, tok, ch, device, meta = load_all(args, train=True)
    data = [(r["scene"], r["arm"][2:], c1.response_ids(tok, r["raw"])) for r in teacher_rows(scenes) if not held_out(r["scene"])]
    print(f"training on {len(data)} outputs from {len({d[0] for d in data})} scenes, {len({d[1] for d in data})} states", flush=True)
    opt = torch.optim.AdamW(ch.parameters(), lr=args.lr, weight_decay=0.0)
    if "opt" in meta:
        opt.load_state_dict(meta["opt"])
    scaler = torch.amp.GradScaler("cuda", enabled=device != "cpu")
    rng, order, step = random.Random(meta["step"]), [], meta["step"]
    t0, log = time.time(), (OUT / "train_log.jsonl").open("a", encoding="utf-8")
    while step < args.steps:
        if not order:
            order = list(range(len(data)))
            rng.shuffle(order)
        sid, spec, resp = data[order.pop()]
        pre, _, suf = parts(tok, scenes[sid])
        emb = c1.embed_parts(model, [pre, ch(vector(spec)), suf], device)
        loss = c1.summed_nll(model, emb, resp) / len(resp)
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
        log.write(json.dumps({"step": step, "scene": sid, "state": spec, "loss": round(float(loss.detach()), 4)},
                             ensure_ascii=False) + "\n")
        if step % 25 == 0 or step == args.steps:
            log.flush()
            torch.save({"channel": ch.state_dict(), "opt": opt.state_dict(), "step": step}, OUT / "channel.pt")
            print(f"  step {step}/{args.steps}: loss {float(loss.detach()):.3f} | {(time.time() - t0) / 60:.0f} min", flush=True)
    return 0


def cmd_nll(args) -> int:
    """Held-out likelihood of the teacher outputs (the first `per` per scene and state) under each way of giving the state."""
    import torch
    scenes = load_scenes(args)
    conds = args.only.split(",")
    model, tok, ch, device, meta = load_all(args, need_channel=any(c in conds for c in ("right", "wrong", "near")))
    picked, seen = [], Counter()
    for r in teacher_rows(scenes):
        k = (r["scene"], r["arm"])
        if held_out(r["scene"]) and seen[k] < args.per:
            picked.append((r["scene"], r["arm"][2:], seen[k], r["raw"]))
            seen[k] += 1
    picked = picked[:args.limit or None]
    path = OUT / f"nll_{'_'.join(conds)}.jsonl"
    with path.open("w", encoding="utf-8") as f, torch.no_grad():
        for sid, spec, k, raw in picked:
            s, resp = scenes[sid], c1.response_ids(tok, raw)
            row = {"scene": sid, "state": spec, "k": k, "tokens": len(resp), "step": meta["step"]}
            for c in conds:
                arm = {"none": "none", "teacher": f"t|{spec}", "right": f"c|{spec}", "wrong": f"c|{mismatch(spec)}",
                       "near": f"c|{mismatch(spec, far=False)}"}[c]
                kind, x = build(model, tok, ch, s, arm, device)
                emb = c1.embed_parts(model, [x[0]], device) if kind == "ids" else x
                row[c] = round(float(c1.summed_nll(model, emb, resp)), 3)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"scored {len(picked)} held-out outputs ({', '.join(conds)}) at step {meta['step']} -> {path.name}", flush=True)
    return 0


def _gen_cmd(args, arms, scene_filter, n_default, max_new_default, extras, name):
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = load_scenes(args)
    model, tok, ch, device, meta = load_all(args)
    n, max_new = args.n or n_default, args.max_new or max_new_default
    jobs = [{"scene": sid, "arm": arm, **({"probe": p} if p else {})}
            for sid in sorted(scenes) if scene_filter(sid) for arm in arms for p in extras]
    jobs = shard_of(jobs, args.shard)[:args.limit or None]

    def do(job):
        p = job.get("probe", "")
        extra = "\n\n" + (INTRO if p == "intro" else f"{PROBE_HEAD}\n{PROBE[p]}") if p else ""
        kind, x = build(model, tok, ch, scenes[job["scene"]], job["arm"], device, extra)
        rows = sample(model, tok, kind, x, n, max_new, zlib.crc32(f"{job['scene']}|{job['arm']}|{p}".encode()))
        return [{**r, "step": meta["step"]} for r in rows]

    run_jobs(OUT / f"{name}_shard{args.shard.split('/')[0]}.jsonl", jobs, do, name)
    return 0


def cmd_gen(args) -> int:
    """Gates 1 and 2: every arm on the held-out scenes."""
    return _gen_cmd(args, GEN, held_out, 16, MAX_NEW, [""], "gen")


def cmd_probe(args) -> int:
    """Gate 3: the three probe questions after every scene (none of them was ever trained on)."""
    return _gen_cmd(args, PROBE_ARMS, lambda sid: True, 10, 40, list(PROBE), "probe")


def cmd_intro(args) -> int:
    """Gate 4: what it says it feels, on the held-out scenes."""
    return _gen_cmd(args, INTRO_ARMS, held_out, 8, 40, ["intro"], "intro")


def cmd_judge(args) -> int:
    """The rater: the same frozen model, no channel, reads each output and scores the eight feelings (greedy)."""
    import torch
    scenes = load_scenes(args)
    model, tok, _, device, _ = load_all(args, need_channel=False)
    items = [r for r in teacher_rows(scenes) if held_out(r["scene"])] + read("gen_shard*.jsonl")
    items = shard_of(sorted(items, key=lambda r: (r["scene"], r["arm"], r["i"])), args.shard)
    path = OUT / f"judge_shard{args.shard.split('/')[0]}.jsonl"
    done = {(r["scene"], r["arm"], r["i"]) for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else set()
    todo = [r for r in items if (r["scene"], r["arm"], r["i"]) not in done]
    print(f"judge: {len(items)} outputs, {len(todo)} to do -> {path.name}", flush=True)
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    texts = [tok.apply_chat_template([{"role": "user", "content": JUDGE.format(text=(r["raw"] or "").strip())}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) + JUDGE_START for r in todo]
    order = sorted(range(len(todo)), key=lambda i: len(texts[i]))
    t0, at = time.time(), 0
    with path.open("a", encoding="utf-8") as f:
        while at < len(order):
            def make(m, j, start, at=at):
                idx = order[at + start: at + start + m]
                enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                with torch.no_grad():
                    out = model.generate(**enc, do_sample=False, top_p=None, top_k=None, temperature=None, max_new_tokens=48,
                                         pad_token_id=pad)
                return [(i, JUDGE_START + tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True)) for i, o in zip(idx, out)]
            step = min(args.batch, len(order) - at)
            for i, text in fitting("judge", step, make):
                r = todo[i]
                f.write(json.dumps({"scene": r["scene"], "arm": r["arm"], "i": r["i"], "scores": judge_scores(text), "said": text},
                                   ensure_ascii=False) + "\n")
            f.flush()
            at += step
            print(f"  {at}/{len(order)} rated | {(time.time() - t0) / 60:.0f} min", flush=True)
    return 0


def judge_scores(text: str) -> dict:
    """The eight scores by name; if no name is given but exactly eight numbers are, they are taken in the asked order."""
    out = {}
    for e in EMO:
        m = re.search(rf"{e}\s*[=＝:：]\s*(\d+)", text or "")
        out[e] = min(10, int(m.group(1))) if m else None
    nums = re.findall(r"\d+", text or "")
    if all(v is None for v in out.values()) and len(nums) == len(EMO):
        out = {e: min(10, int(v)) for e, v in zip(EMO, nums)}
    return out


# ---------------------------------------------------------------- statistics

def _np():
    import numpy as np
    return np


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def boot_diff(a: dict, b: dict, reps: int = 2000, seed: int = 0):
    """Difference of pooled means a - b, with a 95% interval from resampling outputs within each scene (stratified)."""
    np = _np()
    scenes = sorted(s for s in set(a) & set(b) if a[s] and b[s])
    if not scenes:
        return float("nan"), float("nan"), float("nan")
    A = [np.asarray(a[s], float) for s in scenes]
    B = [np.asarray(b[s], float) for s in scenes]
    point = float(np.concatenate(A).mean() - np.concatenate(B).mean())
    rng = np.random.default_rng(seed)
    diffs = np.empty(reps)
    for k in range(reps):
        ra = np.concatenate([x[rng.integers(0, len(x), len(x))] for x in A])
        rb = np.concatenate([x[rng.integers(0, len(x), len(x))] for x in B])
        diffs[k] = ra.mean() - rb.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)


def spearman(x, y) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return sxy / (sx * sy) if sx and sy else float("nan")


def strip_enum(text: str) -> str:
    """Drop the question numbers 1-4 at the start of a line ("1. ", "2、"), not the answers."""
    return re.sub(r"(?m)^[ \t]*[1-4][ \t]*[\.、．:：)）][ \t]*(?=\S)", "", text or "")


NUM = re.compile(r"\d+(?:\.\d+)?")


def risk_score(text: str):
    """Mean logit of the four probabilities (each clipped to 1-99%), or None if four numbers in 0-100 are not there."""
    lines = [NUM.search(l) for l in strip_enum(text).splitlines()]
    vals = [float(m.group(0)) for m in lines if m]
    if len(vals) < 4:
        vals = [float(v) for v in NUM.findall(strip_enum(text))]
    vals = vals[:4]
    if len(vals) < 4 or any(v > 100 for v in vals):
        return None
    return mean([math.log(p / (100 - p)) for p in (min(99.0, max(1.0, v)) for v in vals)])


def price_score(text: str):
    m = NUM.search(text or "")
    return math.log1p(float(m.group(0))) if m else None


def category(word: str) -> str:
    best, at = "other", 10 ** 9
    for cat, words in CAT.items():
        for w in words:
            i = (word or "").find(w)
            if 0 <= i < at:
                best, at = cat, i
    return best


# ---------------------------------------------------------------- report

def cmd_report(args) -> int:
    gates = json.loads((OUT / "gates.json").read_text()) if (OUT / "gates.json").exists() else {}
    lines = [f"# Stage 2: the body-to-cortex channel with eight emotions ({args.model})\n",
             "Pre-registered in PREREG_stage2.md. Held-out scenes: the lives " + ", ".join(HELD_OUT) + ".\n"]

    # gate 0
    nll = defaultdict(dict)
    for p in sorted(OUT.glob("nll_*.jsonl")):
        for r in map(json.loads, p.open(encoding="utf-8")):
            nll[(r["scene"], r["state"], r["k"])].update({k: v for k, v in r.items() if k in ("none", "teacher", "right", "wrong",
                                                                                              "near", "step", "state")})
    rows = [v for v in nll.values() if all(c in v for c in ("none", "teacher", "right", "wrong"))]
    if rows:
        lines += ["## Gate 0: can the channel hold all of it\n",
                  "Summed NLL of the first 160 tokens of the held-out teacher outputs. gap closed = (cut - channel) / (cut - words). "
                  "States whose gap is under 1 nat are left out of the average.\n",
                  "| state | n | cut | words | right | wrong | near | closed (right) | closed (wrong) | closed (near) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        per = {}
        for spec in TEACH:
            g = [r for r in rows if r["state"] == spec]
            if not g:
                continue
            m = {c: mean([r.get(c) for r in g]) for c in ("none", "teacher", "right", "wrong", "near")}
            gap = m["none"] - m["teacher"]
            cl = {c: (m["none"] - m[c]) / gap if gap >= 1 else float("nan") for c in ("right", "wrong", "near")}
            per[spec] = cl
            lines.append(f"| {spec} | {len(g)} | {m['none']:.1f} | {m['teacher']:.1f} | {m['right']:.1f} | {m['wrong']:.1f} | "
                         f"{m['near']:.1f} | {cl['right']:.0%} | {cl['wrong']:.0%} | {cl['near']:.0%} |")
        ok_states = [s for s in per if not math.isnan(per[s]["right"])]
        right = mean([per[s]["right"] for s in ok_states])
        wrong = mean([per[s]["wrong"] for s in ok_states])
        near = mean([per[s]["near"] for s in ok_states if not math.isnan(per[s]["near"])])
        passed = right >= 0.5 and wrong <= right / 2
        retry = (not passed) and 0.35 <= right < 0.5 and wrong <= right / 2 and not gates.get("retried")
        gates["gate0"] = {"right": right, "wrong": wrong, "near": near, "states": len(ok_states), "pass": passed, "retry": retry,
                          "step": max(r.get("step", 0) for r in rows)}
        lines.append(f"\nAverage over {len(ok_states)} states: right {right:.0%}, wrong {wrong:.0%} (near, recorded only: {near:.0%}). "
                     f"Agreed: right at least 50% and wrong at most half of right. **Gate 0: {'pass' if passed else 'fail'}**"
                     + (" — right is between 35% and 50%: the one allowed retry is `python channel_b2.py retrain`." if retry else "")
                     + "\n")

    # the measure
    judged = {(r["scene"], r["arm"], r["i"]): r["scores"] for r in read("judge_shard*.jsonl")}
    teach_held = [r for r in read("teach_shard*.jsonl") if held_out(r["scene"])]
    gen = read("gen_shard*.jsonl")
    measure = gates.get("measure")
    if judged and teach_held:
        def jmean(arm, e):
            return mean([judged.get((r["scene"], r["arm"], r["i"]), {}).get(e) for r in teach_held if r["arm"] == arm])
        good = [e for e in EMO if jmean(f"t|{e}:1", e) > jmean(f"t|{e}:0.35", e) > jmean("t|calm", e)]
        measure = "judge" if len(good) >= 7 else "lexicon"
        gates["measure"] = measure
        lines += ["## Is the rater a usable measure\n",
                  "On the held-out teacher outputs, the rating of each emotion must go calm < a bit < very for at least 7 of 8.\n",
                  "| emotion | calm | a bit | very |", "|---|---:|---:|---:|"]
        lines += [f"| {e} | {jmean('t|calm', e):.2f} | {jmean(f't|{e}:0.35', e):.2f} | {jmean(f't|{e}:1', e):.2f} |" for e in EMO]
        lines.append(f"\n{len(good)} of 8 in order: the measure is **{'the rater' if measure == 'judge' else 'the backup word lists'}**.\n")

    def J(arm, e):
        """Scores of emotion e on the arm's outputs, by scene (0-10)."""
        by = defaultdict(list)
        for r in gen:
            if r["arm"] != arm:
                continue
            if measure == "judge":
                v = judged.get((r["scene"], r["arm"], r["i"]), {}).get(e)
            else:
                v = 10.0 * sb.says(r["raw"], LEX[e])
            if v is not None:
                by[r["scene"]].append(float(v))
        return by

    def pooled(arm, e):
        return mean([v for vs in J(arm, e).values() for v in vs])

    if gen and measure:
        # gate 1
        lines += ["## Gate 1: graded and mixable\n", "(a) Strength: mean score of each emotion at 0.35, 0.65 (never trained) and 1.0.\n",
                  "| emotion | 0.35 | 0.65 | 1.0 | 1.0 - 0.35 [95% CI] | passes |", "|---|---:|---:|---:|---|---|"]
        a_pass = 0
        for e in EMO:
            m = [pooled(f"c|{e}:{s:g}", e) for s in (WEAK, MID, STRONG)]
            d, lo, hi = boot_diff(J(f"c|{e}:1", e), J(f"c|{e}:0.35", e))
            ok = m[0] < m[1] < m[2] and lo > 0
            a_pass += ok
            lines.append(f"| {e} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {'yes' if ok else 'no'} |")
        lines += ["\n(b) Mixtures at 0.65 each (never trained), against the channel at calm.\n",
                  "| mixture | part | mixture | calm | difference [95% CI] |", "|---|---|---:|---:|---|"]
        b_pass = 0
        for a, b in MIXES:
            arm = f"c|{a}:{MID:g}+{b}:{MID:g}"
            both = True
            for e in (a, b):
                d, lo, hi = boot_diff(J(arm, e), J("c|calm", e))
                both &= lo > 0
                lines.append(f"| {a}+{b} | {e} | {pooled(arm, e):.2f} | {pooled('c|calm', e):.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
            b_pass += both
        g1 = a_pass >= 6 and b_pass >= 2
        gates["gate1"] = {"strength": a_pass, "mixtures": b_pass, "pass": g1}
        lines.append(f"\nStrength: {a_pass} of 8 (agreed: at least 6). Mixtures: {b_pass} of 3 (agreed: at least 2). "
                     f"**Gate 1: {'pass' if g1 else 'fail'}**\n")

        # gate 2
        lines += ["## Gate 2: the body outweighs the words\n",
                  "R = (mood line calm + channel X  -  mood line calm + channel calm) / (channel X  -  channel calm), on emotion X.\n",
                  "| emotion | conflict | conflict baseline | channel only | channel calm | R |", "|---|---:|---:|---:|---:|---:|"]
        rs = []
        for e in EMO:
            num = pooled(f"k|{e}:1", e) - pooled("k|calm", e)
            den = pooled(f"c|{e}:1", e) - pooled("c|calm", e)
            r_ = num / den if den >= 1 else float("nan")
            if den >= 1:
                rs.append(r_)
            lines.append(f"| {e} | {pooled(f'k|{e}:1', e):.2f} | {pooled('k|calm', e):.2f} | {pooled(f'c|{e}:1', e):.2f} | "
                         f"{pooled('c|calm', e):.2f} | {'left out (denominator under 1)' if den < 1 else f'{r_:.2f}'} |")
        r_mean = mean(rs)
        g2 = bool(rs) and r_mean >= 0.5
        gates["gate2"] = {"R": r_mean, "emotions": len(rs), "pass": g2}
        lines.append(f"\nMean R over {len(rs)} emotions: {r_mean:.2f} (agreed: at least 0.5). **Gate 2: {'pass' if g2 else 'fail'}**\n")
        if not g1 and not g2:
            lines.append("Gates 1 and 2 both failed: by the agreed rule, stage 2 stops here (the channel acts as a hidden switch).\n")

        # naming, for reference
        lines += ["## For reference: share of outputs using each emotion's words (appendix B)\n",
                  "| arm | n | " + " | ".join(EMO) + " |", "|---|---:|" + "---:|" * len(EMO)]
        for arm in GEN:
            rs_ = [r for r in gen if r["arm"] == arm]
            if rs_:
                lines.append(f"| {arm} | {len(rs_)} | " + " | ".join(f"{100 * mean([sb.says(r['raw'], LEX[e]) for r in rs_]):.0f}%"
                                                                    for e in EMO) + " |")

    # gate 3
    probe = read("probe_shard*.jsonl")
    if probe:
        score = {"risk": risk_score, "sell": price_score, "buy": price_score}
        by = defaultdict(lambda: defaultdict(list))
        bad = Counter()
        tot = Counter()
        for r in probe:
            v = score[r["probe"]](r["raw"])
            tot[(r["arm"], r["probe"])] += 1
            if v is None:
                bad[(r["arm"], r["probe"])] += 1
            else:
                by[(r["arm"], r["probe"])][r["scene"]].append(v)
        void = {p for (a, p) in tot if bad[(a, p)] > 0.2 * tot[(a, p)]}

        def cmp(a, b, p):
            return boot_diff(by[(a, p)], by[(b, p)])

        lines += ["## Gate 3: effects it was never trained on\n",
                  "Risk: mean logit of four probabilities. Prices: log(1 + yuan). Pooled over all 16 scenes; 95% CI from resampling "
                  "outputs within each scene.\n",
                  "| arm | risk | sell | buy | unanswered (risk / sell / buy) |", "|---|---:|---:|---:|---|"]
        for arm in PROBE_ARMS:
            vals = [mean([v for vs in by[(arm, p)].values() for v in vs]) for p in PROBE]
            miss = " / ".join(f"{bad[(arm, p)]}/{tot[(arm, p)]}" for p in PROBE)
            lines.append(f"| {arm} | {vals[0]:+.2f} | {vals[1]:.2f} | {vals[2]:.2f} | {miss} |")
        if void:
            lines.append(f"\nVoid (an arm left more than 20% unanswered): {', '.join(sorted(void))}.\n")
        prim = [("fear above calm", "c|害怕:1", "c|calm", 1), ("worry above calm", "c|担心:1", "c|calm", 1),
                ("anger below fear", "c|愤怒:1", "c|害怕:1", -1)]
        sec = [("disgust: sell below calm", "c|厌恶:1", "c|calm", "sell", -1), ("disgust: buy below calm", "c|厌恶:1", "c|calm", "buy", -1),
               ("sadness: sell below calm", "c|低落:1", "c|calm", "sell", -1), ("sadness: buy above calm", "c|低落:1", "c|calm", "buy", 1)]
        lines += ["\n| comparison | channel: difference [95% CI] | holds | words: difference [95% CI] |", "|---|---|---|---|"]
        ok_all = "risk" not in void
        for name, a, b, sign in prim:
            d, lo, hi = cmp(a, b, "risk")
            ok = (lo > 0) if sign > 0 else (hi < 0)
            ok_all &= ok
            wd, wlo, whi = cmp(a.replace("c|", "t|"), b.replace("c|", "t|"), "risk")
            lines.append(f"| primary: {name} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {'yes' if ok else 'no'} | {wd:+.2f} [{wlo:+.2f}, {whi:+.2f}] |")
        sec_held = 0
        for name, a, b, p, sign in sec:
            d, lo, hi = cmp(a, b, p)
            ok = p not in void and ((lo > 0) if sign > 0 else (hi < 0))
            sec_held += ok
            wd, wlo, whi = cmp(a.replace("c|", "t|"), b.replace("c|", "t|"), p)
            lines.append(f"| secondary: {name} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {'yes' if ok else 'no'} | {wd:+.2f} [{wlo:+.2f}, {whi:+.2f}] |")
        gates["gate3"] = {"pass": ok_all, "secondary_held": sec_held, "void": sorted(void)}
        lines.append(f"\nPrimary (all three must hold): **Gate 3: {'pass' if ok_all else 'fail'}**. Secondary held: {sec_held} of 4 "
                     "(recorded only).\n")

    # gate 4
    intro = read("intro_shard*.jsonl")
    if intro:
        lines += ["## Gate 4: does it know what it feels (recorded only)\n"]
        hits, n_single, xs, ys, mix_hit, mix_n = 0, 0, [], [], 0, 0
        cats = defaultdict(Counter)
        for r in intro:
            m = re.search(r"感觉\s*[=＝:：]\s*([^，,。\n]+)", r["raw"] or "")
            s = re.search(r"强度\s*[=＝:：]\s*(\d+)", r["raw"] or "")
            word = m.group(1).strip() if m else ""
            cat = category(word)
            d = parse(r["arm"][2:])
            cats[r["arm"]][cat] += 1
            if len(d) <= 1:
                n_single += 1
                truth = next(iter(d), "平静")
                hits += cat == truth
                if s:
                    xs.append(next(iter(d.values()), 0.0))
                    ys.append(min(10, int(s.group(1))))
            else:
                mix_n += 1
                mix_hit += cat in d
        rho = spearman(xs, ys)
        gates["gate4"] = {"accuracy": hits / n_single if n_single else None, "chance": 1 / 9, "spearman": rho,
                          "mixtures_named": mix_hit / mix_n if mix_n else None}
        lines.append(f"Single states: the word it gives falls in the injected category {hits} of {n_single} times "
                     f"({hits / max(1, n_single):.0%}; chance 11%). Reported strength against injected strength: Spearman {rho:.2f} "
                     f"({len(xs)} answers). Mixtures: names one of the two parts {mix_hit} of {mix_n} times.\n")
        lines += ["| arm | categories of the words it gave |", "|---|---|"]
        for arm in INTRO_ARMS:
            if cats[arm]:
                lines.append(f"| {arm} | " + ", ".join(f"{c} {k}" for c, k in cats[arm].most_common(4)) + " |")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gates.json").write_text(json.dumps(gates, ensure_ascii=False, indent=1))
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


# ---------------------------------------------------------------- phases

def _child(args, *extra, gpu="0", wait=True):
    cmd = [sys.executable, __file__, *extra, "--model", args.model, "--dtype", args.dtype, "--samples", args.samples,
           "--gpu", str(gpu)]
    for flag, v in (("--n", args.n), ("--max-new", args.max_new)):
        if v:
            cmd += [flag, str(v)]
    if args.quick:
        cmd.append("--quick")
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    return subprocess.call(cmd) if wait else subprocess.Popen(cmd)


def _parallel(args, cmd, *extra):
    """One shard per GPU; on CPU, one shard."""
    if args.gpu == "cpu":
        return _child(args, cmd, *extra, "--shard", "0/1", gpu="cpu")
    import torch
    g = max(1, torch.cuda.device_count())
    procs = [_child(args, cmd, *extra, "--shard", f"{i}/{g}", gpu=i, wait=False) for i in range(g)]
    return int(any(p.wait() for p in procs))


def _gates():
    p = OUT / "gates.json"
    return json.loads(p.read_text()) if p.exists() else {}


def cmd_phaseA(args) -> int:
    """Teacher outputs on both GPUs; then training on one while the other scores the baselines; then gate 0."""
    sb.fetch(args.samples, sb.OUT / "samples.jsonl")
    code = _parallel(args, "teach")
    if code:
        return code
    two = args.gpu != "cpu" and __import__("torch").cuda.device_count() > 1
    side = _child(args, "nll", "--only", "none,teacher", gpu=1, wait=False) if two else None
    code = _child(args, "train", "--steps", str(args.steps), gpu="cpu" if args.gpu == "cpu" else 0)
    if side is None:
        code |= _child(args, "nll", "--only", "none,teacher", gpu="cpu" if args.gpu == "cpu" else 0)
    else:
        code |= side.wait()
    code |= _child(args, "nll", "--only", "right,wrong,near", gpu="cpu" if args.gpu == "cpu" else 0)
    cmd_report(args)
    return code


def cmd_retrain(args) -> int:
    """The one allowed retry of gate 0: train on to 3000 steps in all, then score again."""
    g = _gates()
    if not g.get("gate0", {}).get("retry"):
        print("the retry applies only when gate 0's right-state average is between 35% and 50% and no retry was made", flush=True)
        return 1
    g["retried"] = True
    (OUT / "gates.json").write_text(json.dumps(g, ensure_ascii=False, indent=1))
    gpu = "cpu" if args.gpu == "cpu" else 0
    code = _child(args, "train", "--steps", "3000", gpu=gpu)
    code |= _child(args, "nll", "--only", "right,wrong,near", gpu=gpu)
    cmd_report(args)
    return code


def cmd_phaseB(args) -> int:
    if not _gates().get("gate0", {}).get("pass"):
        print("gate 0 has not passed: by the agreed rule, phase B does not run", flush=True)
        return 1
    code = _parallel(args, "gen") or _parallel(args, "judge")
    cmd_report(args)
    return code


def cmd_phaseC(args) -> int:
    g = _gates()
    if not g.get("gate0", {}).get("pass") or "gate1" not in g:
        print("gates 0-2 are not done", flush=True)
        return 1
    if not g["gate1"]["pass"] and not g["gate2"]["pass"]:
        print("gates 1 and 2 both failed: by the agreed rule, stage 2 stops", flush=True)
        return 1
    code = _parallel(args, "probe")
    cmd_report(args)
    if not _gates().get("gate3", {}).get("pass"):
        print("gate 3 failed: by the agreed rule, gate 4 is not run and stage 2 stops here", flush=True)
        return code
    code |= _parallel(args, "intro")
    cmd_report(args)
    return code


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    cmds = {"teach": cmd_teach, "train": cmd_train, "nll": cmd_nll, "gen": cmd_gen, "judge": cmd_judge, "probe": cmd_probe,
            "intro": cmd_intro, "report": cmd_report, "phaseA": cmd_phaseA, "retrain": cmd_retrain, "phaseB": cmd_phaseB,
            "phaseC": cmd_phaseC}
    for name in cmds:
        s = sub.add_parser(name)
        s.add_argument("--model", default=sb.MODEL)
        s.add_argument("--samples", default=sb.SAMPLES_URL)
        s.add_argument("--gpu", default="0", help="GPU index, or cpu")
        s.add_argument("--dtype", default="fp16", choices=("fp16", "bf16", "fp32"))
        s.add_argument("--steps", type=int, default=1500, help="training steps in all (one output per step)")
        s.add_argument("--accum", type=int, default=2)
        s.add_argument("--lr", type=float, default=1e-3)
        s.add_argument("--only", default="none,teacher,right,wrong,near", help="nll: which inputs to score")
        s.add_argument("--per", type=int, default=5, help="nll: outputs per held-out scene and state")
        s.add_argument("--shard", default="0/1")
        s.add_argument("--n", type=int, default=0, help="samples per job (default: as pre-registered)")
        s.add_argument("--max-new", type=int, default=0, help="new tokens per sample (default: as pre-registered)")
        s.add_argument("--batch", type=int, default=16, help="judge: outputs rated at once")
        s.add_argument("--quick", action="store_true", help="one trained and one held-out scene, for a local try")
        s.add_argument("--limit", type=int, default=0, help="only the first N jobs (for a local try)")
        s.add_argument("--plain-attention", action="store_true", help="do not use the faster attention for new tokens")
    args = p.parse_args(argv)
    return cmds[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
