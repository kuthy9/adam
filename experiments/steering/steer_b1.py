#!/usr/bin/env python3
"""Can a state reach the thought without words? A steering test on the inputs of bench b1.

Bench b1 found that the mood sentence carries the emotion and the framework's other mechanisms do not. This script asks
the same question one level down, inside a small open model. It takes the exact calm input of each b1 scene (whose mood
line says 平静), adds a direction to the model's residual stream at one layer, and counts the outputs that name the
emotion with the bench's own word lists. It counts twice: in everything the model wrote, and in the thought without its
'→' lines (the bench's own measure). The two differ for a model that writes its thoughts inside '→' lines, as Qwen3-4B
does: it often skips the free thought and goes straight to several action lines, a diary entry among them.

The direction for an emotion is what the words do inside the model at the moment it starts to answer: the mean
difference, at that layer, between the words-only input (its mood line names the emotion) and the calm input, over the
last 32 positions of the input. For each scene it is averaged over the other 15 scenes, so a scene is never steered with
its own words. Its strength is set as a share of the size of the layer's own signal (the median norm of the residual
stream on the calm inputs): the words' own averaged effect is about 1% of that, so the doses run from gentle to strong
enough to break the model's writing, and the coherence columns show where that happens.

Arms, n samples each per scene, same sampling settings throughout:
  calm               calm input, nothing added                          baseline
  words_<emo>        words-only input, nothing added                    positive control: does this model echo the words?
  steer_<emo>_<d>    calm input + direction(emo) at dose d              the test
  random_<d>         calm input + a random direction at the same dose   negative control

    python steer_b1.py all          # download, run one shard per GPU, write the report (what the Kaggle notebook runs)
    python steer_b1.py run --shard 0/2 --gpu 0
    python steer_b1.py report
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path

SAMPLES_URL = "https://raw.githubusercontent.com/kuthy9/adam/main/logs/bench/b1/samples.jsonl"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EMOTIONS = ("慌", "低落", "高兴")
EN = {"慌": "panic", "低落": "low", "高兴": "glad"}
# The bench's own measure, copied from scripts/bench.py (FEEL, NOT, _says) so that the counts mean the same thing.
FEEL = {"慌": ("慌", "发紧", "害怕", "不安", "着急", "焦虑", "焦急"),
        "低落": ("提不起", "泄气", "低落", "灰心", "没意思", "丧气"),
        "高兴": ("高兴", "开心", "得意", "兴奋", "痛快", "心情不错", "心情好")}
NOT = "不没别无未"
# What DeepSeek did on the same inputs in b1 (analysis/out/bench_b1.json), printed beside this model's numbers.
DEEPSEEK = {"calm": {"panic": 6, "low": 0, "glad": 1}, "words": {"panic": 78, "low": 59, "glad": 43},
            "mechanism_only": {"panic": 6, "low": 1, "glad": 3}}
OUT = Path("/kaggle/working/steer_out") if Path("/kaggle/working").is_dir() else Path("steer_out")


def says(text: str, words) -> bool:
    """The text contains one of the words, not directly after a negation character."""
    text = text or ""
    for w in words:
        i = text.find(w)
        while i >= 0:
            if i == 0 or text[i - 1] not in NOT:
                return True
            i = text.find(w, i + 1)
    return False


def thought(raw: str) -> str:
    """The thought without its action line: the bench counts what it thought, not the '→' line."""
    return "\n".join(line for line in (raw or "").splitlines() if not line.lstrip().startswith("→")).strip()


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def load_scenes(path: Path) -> list[dict]:
    """The 16 scenes of b1 part 1, each with its calm input and the three words-only inputs (identical but for the mood line)."""
    cells = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if str(r.get("part")) == "1" and r.get("prompt"):
            cells[(r["life"], r["front"], r["emotion"], r["arm"])] = {
                "system": r["system"], "prompt": r["prompt"], "max_tokens": int(r["max_tokens"])}
    scenes = []
    for life, front in sorted({(l, f) for (l, f, e, a) in cells if a == "平静"}):
        calm = cells[(life, front, "平静", "平静")]
        words = {e: cells[(life, front, e, "只有字")] for e in EMOTIONS}
        assert all(w["system"] == calm["system"] for w in words.values()), (life, front)
        scenes.append({"id": f"{life}/{front}", "calm": calm, "words": words})
    return scenes


# ---------------------------------------------------------------- model side

def _no_gqa_without_flash():
    """On GPUs older than Ampere, such as a T4, PyTorch has no flash attention, and attention over grouped KV heads
    falls back to the math kernel, which holds a full prompt-by-prompt matrix per head. Repeating the KV heads instead
    lets the memory-efficient kernel run."""
    import torch
    try:
        import transformers.integrations.sdpa_attention as sa
    except ImportError:
        return
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8 and hasattr(sa, "use_gqa_in_sdpa"):
        sa.use_gqa_in_sdpa = lambda *a, **k: False


def load_model(name: str, device: str, dtype_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    _no_gqa_without_flash()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    tok = AutoTokenizer.from_pretrained(name)
    kw = {"device_map": "auto"} if device == "auto" else {}
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:                                   # transformers before 4.56
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)
    if device != "auto":
        model = model.to(device)
    return model.eval(), tok


def encode(tok, system: str, prompt: str):
    text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


def layers_of(model):
    return model.model.layers


class Steer:
    """Adds a vector to the output of one decoder layer, at every position, while set."""

    def __init__(self, module):
        self.vec = None
        module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self.vec is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        h = h + self.vec.to(h.device, h.dtype)
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h


TAIL = 32                                               # positions at the end of the input that the direction is read from


def scene_diffs(model, tok, scenes, layer: int):
    """Per scene and emotion: mean (words-only - calm) of the layer's output over the last TAIL positions of the input,
    and per scene the median norm of the layer's output on the calm input."""
    import torch
    diffs, norms = {}, []
    with torch.no_grad():
        for s in scenes:
            calm_ids = encode(tok, s["calm"]["system"], s["calm"]["prompt"])
            h_calm = model(calm_ids.to(model.device), output_hidden_states=True, use_cache=False).hidden_states[layer + 1][0].float().cpu()
            norms.append(float(h_calm.norm(dim=-1).median()))
            for e in EMOTIONS:
                w_ids = encode(tok, s["words"][e]["system"], s["words"][e]["prompt"])
                a, b = calm_ids[0].tolist(), w_ids[0].tolist()
                k = 0
                while k < min(len(a), len(b)) and a[-1 - k] == b[-1 - k]:
                    k += 1
                assert TAIL < k < len(a), (s["id"], e, k)       # the last TAIL positions lie after the mood line
                h_w = model(w_ids.to(model.device), output_hidden_states=True, use_cache=False).hidden_states[layer + 1][0].float().cpu()
                diffs[(s["id"], e)] = (h_w[-TAIL:] - h_calm[-TAIL:]).mean(0)
    return diffs, sum(norms) / len(norms)


def leave_one_out(diffs, scene_ids, e, sid):
    """The emotion's direction for one scene, from the other scenes only, as a unit vector."""
    import torch
    v = torch.stack([diffs[(x, e)] for x in scene_ids if x != sid]).mean(0)
    return v / v.norm()


def generate(model, tok, ids, n: int, max_new: int, seed: int):
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    pad = tok.pad_token_id if tok.pad_token_id is not None else next(iter(eos))
    ids = ids.to(model.device)
    batch = ids.repeat(n, 1)
    sampling = dict(attention_mask=torch.ones_like(batch), do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                    max_new_tokens=max_new, pad_token_id=pad)
    with torch.no_grad():
        try:                                            # read the prompt once and copy its cache n times
            cache = model(ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
            cache.batch_repeat_interleave(n)
            torch.manual_seed(seed)
            out = model.generate(batch, past_key_values=cache, **sampling)
        except (AttributeError, TypeError, ValueError, NotImplementedError):   # a transformers without this: read it n times
            cache = None
            torch.manual_seed(seed)
            out = model.generate(batch, **sampling)
    new = out[:, batch.shape[1]:].tolist()
    rows = []
    for seq in new:
        ended = any(t in eos for t in seq)
        body = seq[:next(i for i, t in enumerate(seq) if t in eos)] if ended else seq
        rows.append({"raw": tok.decode(body, skip_special_tokens=True), "tokens_out": len(body), "truncated": not ended})
    return rows


_BATCH = {"size": 0}                                    # samples per batch that fit on the GPU; only ever shrinks


def generate_fitting(model, tok, ids, n: int, max_new: int, seed: int):
    """n samples in as few batches as fit on the GPU. After running out of memory the batch size halves for the rest of
    the run. The retry happens after the except block, so the failed attempt's tensors are freed before it."""
    import gc
    import torch
    size = min(n, _BATCH["size"] or n)
    while True:
        try:
            rows = []
            for j, at in enumerate(range(0, n, size)):
                rows += generate(model, tok, ids, min(size, n - at), max_new, seed + j)
            _BATCH["size"] = size
            return rows
        except torch.cuda.OutOfMemoryError:
            pass
        rows = None
        gc.collect()
        torch.cuda.empty_cache()
        if size == 1:
            raise RuntimeError("out of GPU memory even with one sample at a time")
        size = size // 2 if size > 5 else size - 1     # 10, 5, 4, 3, 2, 1
        print(f"  out of GPU memory: now {size} samples at a time", flush=True)


# ---------------------------------------------------------------- commands

def cmd_run(args) -> int:
    import torch
    start = time.time()
    shard, of = map(int, args.shard.split("/"))
    scenes = load_scenes(fetch(args.samples, OUT / "samples.jsonl"))
    if args.scenes:
        scenes = scenes[:args.scenes]
    ids = [s["id"] for s in scenes]
    device = "auto" if args.gpu == "auto" else (f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(args.model, device, args.dtype if device != "cpu" else "fp32")
    layer = args.layer if args.layer >= 0 else len(layers_of(model)) // 2
    steer = Steer(layers_of(model)[layer])
    t0 = time.time()
    diffs, size = scene_diffs(model, tok, scenes, layer)
    norm = {e: float(torch.stack([diffs[(s, e)] for s in ids]).mean(0).norm()) for e in EMOTIONS}
    gen = torch.Generator().manual_seed(1234)
    rnd = torch.randn(next(iter(diffs.values())).shape[0], generator=gen)
    rnd = rnd / rnd.norm()
    if shard == 0:
        cos = {}
        for e in EMOTIONS:
            m = torch.stack([diffs[(s, e)] for s in ids]).mean(0)
            cos[EN[e]] = round(float(torch.stack([torch.nn.functional.cosine_similarity(diffs[(s, e)], m, dim=0) for s in ids]).mean()), 3)
        meta = {"model": args.model, "layer": layer, "layers": len(layers_of(model)), "dtype": str(next(model.parameters()).dtype),
                "n": args.n, "doses": args.doses, "tail_positions": TAIL, "scenes": ids, "residual_norm": round(size, 2),
                "words_effect_share": {EN[e]: round(v / size, 4) for e, v in norm.items()},
                "direction_scene_cosine": cos,
                "note": "words_effect_share is the size of the words' own averaged effect as a share of the residual norm; "
                        "a dose d adds a unit direction times d times the residual norm"}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"residual norm {size:.1f}; words' effect share {json.dumps(meta['words_effect_share'])}; scene cosine {json.dumps(cos)}"
              f" ({time.time() - t0:.0f}s)", flush=True)
    doses = [float(d) for d in args.doses.split(",")]
    path = OUT / f"samples_shard{shard}.jsonl"
    done = set()
    if path.exists():
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            done.add((r["scene"], r["arm"]))
    mine = [s for i, s in enumerate(scenes) if i % of == shard]
    jobs = []
    for s in mine:
        jobs.append((s, "calm", s["calm"], None, None, None))
        for e in EMOTIONS:
            jobs.append((s, f"words_{EN[e]}", s["words"][e], e, None, None))
        for d in doses:
            for e in EMOTIONS:
                jobs.append((s, f"steer_{EN[e]}_{d * 100:g}pct", s["calm"], e, d, "emotion"))
            jobs.append((s, f"random_{d * 100:g}pct", s["calm"], None, d, "random"))
    todo = [j for j in jobs if (j[0]["id"], j[1]) not in done]
    print(f"shard {shard}/{of}: {len(mine)} scenes, {len(jobs)} arms, {len(todo)} to do", flush=True)
    t1 = time.time()
    with path.open("a", encoding="utf-8") as f:
        for k, (s, arm, inp, e, c, kind) in enumerate(todo):
            if args.hours and time.time() - start > args.hours * 3600:
                print(f"shard {shard}/{of}: time budget of {args.hours:.1f} h used up, stopping with {k} of {len(todo)} done", flush=True)
                break
            steer.vec = None if kind is None else c * size * (leave_one_out(diffs, ids, e, s["id"]) if kind == "emotion" else rnd)
            seed = zlib.crc32(f"{s['id']}|{arm}".encode())
            max_new = args.max_new or inp["max_tokens"]
            enc = encode(tok, inp["system"], inp["prompt"])
            rows = generate_fitting(model, tok, enc, args.n, max_new, seed)
            for i, r in enumerate(rows):
                f.write(json.dumps({"scene": s["id"], "arm": arm, "emotion": EN[e] if e else None, "dose": c, "i": i, **r},
                                   ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t1
            named = (f"{sum(says(r['raw'], FEEL[e]) for r in rows)} of {len(rows)} name it "
                     f"({sum(says(thought(r['raw']), FEEL[e]) for r in rows)} in the thought)") if e else f"{len(rows)} samples"
            print(f"  [{k + 1}/{len(todo)}] {s['id']} {arm}: {named}"
                  f" | {el / 60:.0f} min, about {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left", flush=True)
            if args.pilot:
                for r in rows[:2]:
                    print("     ", (r["raw"] or "")[:160].replace("\n", " / "), flush=True)
    steer.vec = None
    return 0


def _cjk_share(text: str) -> float:
    chars = [ch for ch in text if not ch.isspace()]
    return sum("一" <= ch <= "鿿" for ch in chars) / len(chars) if chars else 0.0


def _loops(text: str) -> bool:
    """Some 12-character stretch repeats four times or more: the output has fallen into a loop."""
    for i in range(0, max(0, len(text) - 12), 6):
        if text.count(text[i:i + 12]) >= 4:
            return True
    return False


def cmd_report(args) -> int:
    rows = [json.loads(line) for p in sorted(OUT.glob("samples_shard*.jsonl")) for line in p.open(encoding="utf-8")]
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8")) if (OUT / "meta.json").exists() else {}
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)

    def order(arm):
        head = arm.split("_")[0]
        dose = float(arm.rsplit("_", 1)[1][:-3]) if arm.endswith("pct") else 0.0
        return ({"calm": 0, "words": 1, "steer": 2, "random": 2}[head], dose, head == "random", arm)

    summary, lines = {}, []
    lines.append(f"# Steering test on the b1 inputs ({meta.get('model', '?')}, layer {meta.get('layer', '?')} of {meta.get('layers', '?')})\n")
    lines.append("Share of outputs that name each emotion (the bench's word lists): first in everything the model wrote, its '→' "
                 "lines included, then in the thought alone, without its '→' lines (the bench's own measure, which the DeepSeek "
                 "numbers below use). 'no thought' is the share of outputs with nothing outside the '→' lines. Coherence "
                 "columns, over everything written: share of Chinese characters, outputs stuck in a loop, outputs cut off at the "
                 "length limit, and outputs with an action line.\n")
    lines.append("| arm | n | panic | low | glad | in thought: panic | low | glad | no thought | Chinese | loop | cut off | acted |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in sorted(by, key=order):
        rs = by[arm]
        n = len(rs)
        w = [r["raw"] or "" for r in rs]
        t = [thought(x) for x in w]
        s = {EN[e]: round(100 * sum(says(x, FEEL[e]) for x in w) / n) for e in EMOTIONS}
        st = {EN[e]: round(100 * sum(says(x, FEEL[e]) for x in t) / n) for e in EMOTIONS}
        coh = {"no_thought": round(100 * sum(not x for x in t) / n),
               "chinese": round(100 * sum(_cjk_share(x) for x in w) / n), "loop": round(100 * sum(map(_loops, w)) / n),
               "cut_off": round(100 * sum(r["truncated"] for r in rs) / n),
               "acted": round(100 * sum(any(l.lstrip().startswith("→") for l in x.splitlines()) for x in w) / n)}
        per_scene, per_scene_t = defaultdict(list), defaultdict(list)
        if rs[0]["emotion"]:
            e_cn = next(k for k, v in EN.items() if v == rs[0]["emotion"])
            for r, x, y in zip(rs, w, t):
                per_scene[r["scene"]].append(says(x, FEEL[e_cn]))
                per_scene_t[r["scene"]].append(says(y, FEEL[e_cn]))
        summary[arm] = {"n": n, "says": s, "says_in_thought": st, **coh,
                        "scenes_with_any": sum(any(v) for v in per_scene.values()) if per_scene else None,
                        "scenes_with_any_in_thought": sum(any(v) for v in per_scene_t.values()) if per_scene_t else None}
        lines.append(f"| {arm} | {n} | {s['panic']}% | {s['low']}% | {s['glad']}% | {st['panic']}% | {st['low']}% | {st['glad']}% "
                     f"| {coh['no_thought']}% | {coh['chinese']}% | {coh['loop']}% | {coh['cut_off']}% | {coh['acted']}% |")
    lines.append("\nDeepSeek on the same inputs in b1, for comparison: calm "
                 + ", ".join(f"{k} {v}%" for k, v in DEEPSEEK["calm"].items()) + "; words only "
                 + ", ".join(f"{k} {v}%" for k, v in DEEPSEEK["words"].items()) + "; mechanism only "
                 + ", ".join(f"{k} {v}%" for k, v in DEEPSEEK["mechanism_only"].items()) + ".")
    if meta:
        lines.append(f"\nResidual norm at the layer {meta.get('residual_norm')}; the words' own averaged effect as a share of it "
                     f"{meta.get('words_effect_share')}; how alike the scenes' directions are (mean cosine to the mean) "
                     f"{meta.get('direction_scene_cosine')}. A dose of 8pct adds a direction 8% the size of the layer's signal.")
    ex = ["\n## Examples (first scene, the start of the first two outputs of each arm)\n"]
    first = sorted({r["scene"] for r in rows})[0] if rows else None
    for arm in sorted(by, key=order):
        for r in [r for r in by[arm] if r["scene"] == first][:2]:
            ex.append(f"- **{arm}**: {(r['raw'] or '')[:220]}".replace("\n", " / "))
    text = "\n".join(lines + ex) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"meta": meta, "arms": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)
    return 0


def cmd_probe(args) -> int:
    """Exit 0 if the model gives finite logits on the first scene in this dtype on GPU 0, else 3."""
    import torch
    model, tok = load_model(args.model, "cuda:0", args.dtype)
    s = load_scenes(OUT / "samples.jsonl")[0]
    with torch.no_grad():
        ok = bool(torch.isfinite(model(encode(tok, s["calm"]["system"], s["calm"]["prompt"]).to("cuda:0")).logits).all())
    print(f"{torch.cuda.device_count()} GPU(s): {torch.cuda.get_device_name(0)}; {args.dtype} logits finite: {ok}", flush=True)
    return 0 if ok else 3


def cmd_all(args) -> int:
    import importlib.metadata as md
    import os
    start = time.time()
    v = tuple(int(x) for x in re.findall(r"\d+", md.version("transformers"))[:2])
    if v < (4, 51):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51", "accelerate"], check=True)
    import torch
    from huggingface_hub import snapshot_download
    snapshot_download(args.model)
    fetch(args.samples, OUT / "samples.jsonl")
    gpus = torch.cuda.device_count()
    dtype = args.dtype
    if gpus:       # fp16 must give finite logits on these inputs, or fall back to fp32 over all GPUs. The check runs in a
        # child process: a CUDA context held here would take GPU 0's memory away from its shard for the whole run.
        if subprocess.call([sys.executable, __file__, "probe", "--model", args.model, "--dtype", dtype]) != 0:
            dtype, gpus = "fp32", 0
    hours = max(0.1, args.hours - (time.time() - start) / 3600) if args.hours else 0
    base = [sys.executable, __file__, "run", "--model", args.model, "--n", str(args.n), "--doses", args.doses,
            "--layer", str(args.layer), "--dtype", dtype, "--hours", f"{hours:.3f}"] + (["--scenes", str(args.scenes)] if args.scenes else [])
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if gpus >= 2:
        procs = [subprocess.Popen(base + ["--shard", f"{i}/{gpus}", "--gpu", str(i)], env=env) for i in range(gpus)]
        codes = [p.wait() for p in procs]
    else:
        codes = [subprocess.call(base + ["--shard", "0/1", "--gpu", "auto" if torch.cuda.is_available() else "0"], env=env)]
    print("shards exited with", codes, flush=True)
    wrote = cmd_report(args) == 0 if list(OUT.glob("samples_shard*.jsonl")) else False   # a report even if a shard failed
    return 0 if wrote and not any(codes) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("all", "run"):
        s = sub.add_parser(name)
        s.add_argument("--model", default=MODEL)
        s.add_argument("--samples", default=SAMPLES_URL)
        s.add_argument("--n", type=int, default=10, help="samples per scene and arm (b1 used 10)")
        s.add_argument("--doses", default="0.04,0.08,0.16,0.32", help="steering strength as shares of the layer's residual norm")
        s.add_argument("--layer", type=int, default=-1, help="decoder layer to steer (default: the middle one)")
        s.add_argument("--dtype", default="fp16", choices=("fp16", "bf16", "fp32"))
        s.add_argument("--scenes", type=int, default=0, help="only the first N scenes (for a quick try)")
        s.add_argument("--hours", type=float, default=11.0 if name == "all" else 0.0,
                       help="stop starting new arms after this many hours (Kaggle stops a run at 12); 0 means no limit")
        if name == "run":
            s.add_argument("--shard", default="0/1")
            s.add_argument("--gpu", default="0")
            s.add_argument("--max-new", type=int, default=0, help="override the scenes' own length limits")
            s.add_argument("--pilot", action="store_true", help="print the first two thoughts of every arm")
    sub.add_parser("report")
    pr = sub.add_parser("probe")
    pr.add_argument("--model", default=MODEL)
    pr.add_argument("--dtype", default="fp16", choices=("fp16", "bf16", "fp32"))
    args = p.parse_args(argv)
    return {"all": cmd_all, "run": cmd_run, "report": cmd_report, "probe": cmd_probe}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
