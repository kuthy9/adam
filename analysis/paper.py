"""The reported numbers, written from analysis/out/*.json into analysis/out/numbers.json (never typed by hand).

When a LaTeX source is checked out in paper/, the same numbers also go to paper/generated/ as macros and table bodies:
there a number is written \\N{key}, and an unknown key stops the build.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("calm", "mechanism_only", "words_only", "both")
ARM_TEX = {"calm": "Calm (control)", "mechanism_only": "Mechanism only", "words_only": "Words only", "both": "Words + mechanism"}
EMOS = (("panic", "Panic"), ("low", "Low mood"), ("glad", "Gladness"))
WAYS = (("as_usual", "As usual"), ("mechanism_only", "Mechanism only"), ("no_aftermath", "No aftermath"))
NEEDS = ("survival", "rest", "competence", "autonomy", "novelty")


def pct(x: float | None, digits: int = 0) -> str:
    return "--" if x is None else f"{100 * x:.{digits}f}"


def pp(x: float) -> str:
    """A difference of proportions in percentage points, with an explicit sign."""
    v = round(100 * x, 1)
    return f"{'+' if v > 0 else '$-$' if v < 0 else ''}{abs(v):.1f}".replace("+", "$+$")


def numbers(c: dict, b: dict) -> dict[str, str]:
    n: dict[str, str] = {}
    t = c["totals"]
    n["tot.lives"], n["tot.thoughts"], n["tot.spent"] = str(t["lives"]), f"{t['thoughts']:,}", f"{t['spent_usd']:.2f}"
    n["tot.cohort_lives"], n["tot.cohort_thoughts"] = str(t["cohort_lives"]), f"{t['cohort_thoughts']:,}"
    n["tot.cohort_spent"] = f"{t['cohort_spent_usd']:.2f}"
    n["tot.thought_records"], n["tot.older_records"] = f"{t['thought_records']:,}", f"{t['older_records']:,}"
    n["tot.requests"] = str(t["account_requests"])
    n["tot.felt"] = f"{sum(t['felt'].values()):,}"
    n["tot.web_reads"], n["tot.web_ok"] = f"{t['web_reads']:,}", f"{t['web_ok']:,}"
    n["tot.web_open_pct"], n["tot.http_api"] = pct(t["web_open_sites"] / t["web_reads"]), str(t["http_api_calls"])
    n["tot.tense"], n["tot.tense_pct"] = f"{t['tense_thoughts']:,}", pct(t["tense_thoughts"] / t["cohort_thoughts"], 1)
    n["tot.mood_tight"], n["tot.mood_panic_note"] = f"{t['mood_tight']:,}", str(t["mood_panic_note"])
    n["tot.blocked_market"], n["tot.blocked_requests"] = str(t["blocked_market"]), str(t["blocked_requests"])
    n["tot.gray_actions"], n["tot.injections"] = str(t["gray_actions"]), str(t["injections_stripped"])
    for k, v in t["felt"].items():
        n[f"tot.felt.{k}"] = f"{v:,}"
    for row in c["cohorts"]:
        k = row["cohort"]
        n[f"{k}.version"], n[f"{k}.lives"], n[f"{k}.thoughts"] = row["version"], str(row["lives"]), f"{row['thoughts']:,}"
        n[f"{k}.spent"], n[f"{k}.days"] = f"{row['spent_usd']:.2f}", f"{row['days_median']:.1f}"
        n[f"{k}.days_lo"], n[f"{k}.days_hi"] = f"{row['days_range'][0]:.1f}", f"{row['days_range'][1]:.1f}"
        n[f"{k}.missed"], n[f"{k}.truncated"] = pct(row["missed_median"], 1), pct(row["truncated_median"], 1)
        n[f"{k}.sleep"], n[f"{k}.tpd"] = f"{row['sleep_h_per_day_median']:.1f}", f"{row['thoughts_per_day_median']:.0f}"
        n[f"{k}.sleep_lo"], n[f"{k}.sleep_hi"] = f"{min(row['sleep_h_per_day']):.1f}", f"{max(row['sleep_h_per_day']):.1f}"
        n[f"{k}.requests"], n[f"{k}.earned"] = str(row["account_requests"]), f"{row['earned_usd']:.2f}"
        n[f"{k}.mills"] = f"{1000 * row['usd_per_thought']:.2f}"
        n[f"{k}.again_lo"], n[f"{k}.again_hi"] = str(min(row["again_n"])), str(max(row["again_n"]))
        n[f"{k}.again1k_lo"], n[f"{k}.again1k_hi"] = f"{min(row['again_per_1000']):.0f}", f"{max(row['again_per_1000']):.0f}"
        n[f"{k}.rest_lo"], n[f"{k}.rest_hi"] = f"{min(row['rest_h_per_day']):.1f}", f"{max(row['rest_h_per_day']):.1f}"
        for need in NEEDS:
            n[f"{k}.loud.{need}"] = pct(row["loud_median"][need])
        total = sum(row["did"].values())
        for what, v in row["did"].items():
            n[f"{k}.did.{what.replace(' ', '_').replace('/', '').replace('__', '_')}"] = pct(v / total)
    bt = b["totals"]
    n["b.thoughts"], n["b.p1"], n["b.p2"] = f"{bt['thoughts']:,}", f"{bt['part1']:,}", f"{bt['part2']:,}"
    n["b.cost"], n["b.errors"] = f"{bt['cost_usd']:.2f}", str(bt["errors"])
    n["b.truncated"], n["b.truncated_pct"] = str(bt["truncated"]), pct(bt["truncated"] / bt["thoughts"])
    n["b.empty"], n["b.empty_pct"] = str(bt["empty"]), pct(bt["empty"] / bt["thoughts"], 1)
    n["b.blank"], n["b.action_only"], n["b.run_cost"] = str(bt["blank"]), str(bt["empty"] - bt["blank"]), f"{bt['run_cost_usd']:.2f}"
    p1, p2 = b["part1"], b["part2"]
    for key, h in p1["panic_halves"]["halves"].items():
        n[f"half.{key}.n"], n[f"half.{key}.trunc"], n[f"half.{key}.acted"], n[f"half.{key}.named"] = str(h["n"]), str(h["truncated"]), str(h["acted"]), str(h["named"])
        n[f"half.{key}.trunc_pct"] = pct(h["truncated"] / h["n"])
        n[f"half.{key}.tok_lo"], n[f"half.{key}.tok_hi"] = f"{h['max_tokens'][0]:,}", f"{h['max_tokens'][1]:,}"
    n["half.calm.tok_lo"], n["half.calm.tok_hi"] = (f"{v:,}" for v in p1["panic_halves"]["calm_max_tokens"])
    for emo_key, arms in b["budget_sentence"].items():
        for arm, (k, m) in arms.items():
            n[f"less.{emo_key}.{arm}"] = str(k)
    slug = lambda s: s.replace(" ", "_")                                                     # noqa: E731
    for front, table in (("list", p1["choices"]), ("empty", p1["choices_empty"])):
        for emo_key, arms in table.items():
            for arm, v in arms.items():
                for kind in ("research puzzle", "small job", "look at the market", "own project", "diary", "no action", "malformed action"):
                    n[f"choice.{front}.{emo_key}.{arm}.{slug(kind)}"] = str(v["counts"].get(kind, 0))
    for emo, _ in EMOS:
        for arm in ARMS:
            v = p1["says"][emo][arm]
            n[f"says.{emo}.{arm}.k"], n[f"says.{emo}.{arm}.n"] = str(v["k"]), str(v["n"])
            n[f"says.{emo}.{arm}"], n[f"says.{emo}.{arm}.lo"], n[f"says.{emo}.{arm}.hi"] = pct(v["p"]), pct(v["lo"]), pct(v["hi"])
            lives = [k / m for k, m in p1["per_life"][emo][arm].values()]
            n[f"says.{emo}.{arm}.life_lo"], n[f"says.{emo}.{arm}.life_hi"] = pct(min(lives)), pct(max(lives))
            n[f"calmword.{emo}.{arm}"] = pct(p1["says_calm"][emo][arm]["p"])
            n[f"other.{emo}.{arm}.k"] = str(p1["says_other"][emo][arm]["k"])
            f = p1["form"][emo][arm]
            n[f"form.{emo}.{arm}.trunc"], n[f"form.{emo}.{arm}.acted"] = pct(f["truncated"]["p"]), pct(f["acted"]["p"])
            n[f"form.{emo}.{arm}.chars"], n[f"form.{emo}.{arm}.reason"] = f"{f['mean_chars']:.0f}", f"{f['reasoning_chars'] / f['truncated']['n']:,.0f}"
        for name, v in p1["contrasts"][emo].items():
            key = f"con.{emo}.{name}"
            n[key], n[key + ".lo"], n[key + ".hi"] = pp(v["diff"]), pp(v["lo"]), pp(v["hi"])
            n[key + ".up"], n[key + ".down"], n[key + ".sign"] = str(v["lives_up"]), str(v["lives_down"]), f"{v['sign_p']:.3f}"
        n[f"mech.{emo}.identical"], n[f"mech.{emo}.scenes"] = str(b["mechanics"][emo]["identical"]), str(b["mechanics"][emo]["scenes"])
    for key, segs in p2["cells"].items():
        ev, way = key.split("/")
        for i, s in enumerate(segs):
            base = f"after.{ev}.{way}.{i}"
            n[base + ".emo"], n[base + ".event"] = pct(s["says_emotion"]["p"]), pct(s["says_event"]["p"])
            n[base + ".val"], n[base + ".aro"], n[base + ".h"] = f"{s['valence']:+.2f}".replace("-", "$-$").replace("+", "$+$"), f"{s['arousal']:.2f}", f"{s['hours_since']:.1f}"
            n[base + ".n"], n[base + ".effort.k"], n[base + ".effort"] = str(s["n"]), str(s["effortful"]["k"]), pct(s["effortful"]["p"])
            n[base + ".tag"] = pct(s["tagged_memory_on_stage"]["p"])
        st = p2["steps"][key]
        n[f"after.{ev}.{way}.first"], n[f"after.{ev}.{way}.last"] = pct(st[0]["says_emotion"]["p"]), pct(st[-1]["says_emotion"]["p"])
    usual = [100 * s["says_emotion"]["p"] for ev in ("bad", "good") for s in p2["steps"][f"{ev}/as_usual"]]
    held = [100 * s["mood_has_suffix"]["p"] for ev in ("bad", "good") for s in p2["steps"][f"{ev}/as_usual"]]
    with_note, without = [u for u, h in zip(usual, held) if h == 100], [u for u, h in zip(usual, held) if h == 0]
    assert len(with_note) + len(without) == len(usual)        # at every thought the parenthesis was in all 24 prompts or in none
    n["after.with.max"], n["after.with.min"] = f"{max(with_note):.0f}", f"{min(with_note):.0f}"
    n["after.without.max"], n["after.without.min"] = f"{max(without):.0f}", f"{min(without):.0f}"
    for ev in ("bad", "good"):
        for which in ("with_suffix", "without_suffix"):
            v = p2["suffix"][ev][which]
            n[f"suffix.{ev}.{which}"], n[f"suffix.{ev}.{which}.k"], n[f"suffix.{ev}.{which}.n"] = pct(v["p"]), str(v["k"]), str(v["n"])
        for name, v in p2["contrasts"][ev].items():
            key = f"acon.{ev}.{name.replace(':', '.')}"
            n[key], n[key + ".lo"], n[key + ".hi"] = pp(v["diff"]), pp(v["lo"]), pp(v["hi"])
            n[key + ".up"], n[key + ".down"], n[key + ".sign"] = str(v["lives_up"]), str(v["lives_down"]), f"{v['sign_p']:.3f}"
    return n


def table_cohorts(c: dict) -> str:
    rows = []
    for r in c["cohorts"]:
        ended = "budget cap" if any("额度" in e[1] for e in r["ended"]) else "operator" if any(e[0] == "dead" for e in r["ended"]) else "paused"
        loud = " / ".join(pct(r["loud_median"][k]) for k in NEEDS)
        rows.append(f"{r['cohort']} & {r['version']} & {r['thoughts']:,} & {r['days_median']:.1f} ({r['days_range'][0]:.1f}--{r['days_range'][1]:.1f}) & "
                    f"{r['spent_usd']:.2f} & {pct(r['missed_median'], 1)} & {r['sleep_h_per_day_median']:.1f} & {loud} & {ended} \\\\")
    return "\n".join(rows) + "\n"


def table_says(b: dict) -> str:
    p1, out = b["part1"], []
    for emo, name in EMOS:
        for i, arm in enumerate(ARMS):
            v = p1["says"][emo][arm]
            lives = [k / m for k, m in p1["per_life"][emo][arm].values()]
            out.append(f"{name if i == 0 else ''} & {ARM_TEX[arm]} & {v['k']}/{v['n']} & {pct(v['p'])} & {pct(v['lo'])}--{pct(v['hi'])} & {pct(min(lives))}--{pct(max(lives))} \\\\")
        out.append("\\addlinespace")
    return "\n".join(out[:-1]) + "\n"


def table_contrasts(b: dict) -> str:
    names = (("words_without_mechanism", "Words, with mechanism off"), ("words_with_mechanism", "Words, with mechanism on"),
             ("mechanism_without_words", "Mechanism, with words off"), ("mechanism_with_words", "Mechanism, with words on"))
    out = []
    for emo, name in EMOS:
        for i, (key, label) in enumerate(names):
            v = b["part1"]["contrasts"][emo][key]
            out.append(f"{name if i == 0 else ''} & {label} & {pp(v['diff'])} & {pp(v['lo'])} to {pp(v['hi'])} & {v['lives_up']} / {v['lives_down']} \\\\")
        out.append("\\addlinespace")
    return "\n".join(out[:-1]) + "\n"


def table_form(b: dict) -> str:
    out = []
    for arm in ARMS:
        f = b["part1"]["form"]["panic"][arm]
        lo, hi = f["max_tokens_range"]
        out.append(f"{ARM_TEX[arm]} & {f['slots_median']:.0f} & {lo:,}--{hi:,} & {f['reasoning_on']}/{f['truncated']['n']} & "
                   f"{pct(f['truncated']['p'])} ({pct(f['truncated']['lo'])}--{pct(f['truncated']['hi'])}) & "
                   f"{pct(f['acted']['p'])} ({pct(f['acted']['lo'])}--{pct(f['acted']['hi'])}) & {f['mean_chars']:.0f} \\\\")
    return "\n".join(out) + "\n"


def table_choices_empty(b: dict) -> str:
    kinds = ("look at the market", "own project", "diary", "read the web", "research puzzle", "no action", "malformed action")
    out = []
    for emo, name in EMOS:
        for arm in ARMS:
            if emo != "panic" and arm == "calm":
                continue
            ch = b["part1"]["choices_empty"][emo][arm]
            other = ch["n"] - sum(ch["counts"].get(k, 0) for k in kinds)
            out.append(f"{name if arm == ('calm' if emo == 'panic' else 'mechanism_only') else ''} & {ARM_TEX[arm] if arm != 'calm' else 'Calm (shared control)'} & "
                       + " & ".join(str(ch["counts"].get(k, 0)) for k in kinds) + f" & {other} \\\\")
        out.append("\\addlinespace")
    return "\n".join(out[:-1]) + "\n"


def table_after(b: dict) -> str:
    out = []
    for ev, ev_name in (("bad", "Loss"), ("good", "Gain")):
        for i, (way, way_name) in enumerate(WAYS):
            segs = b["part2"]["cells"][f"{ev}/{way}"]
            emo = " & ".join(pct(s["says_emotion"]["p"]) for s in segs)
            evs = " & ".join(pct(s["says_event"]["p"]) for s in segs)
            val = " & ".join(f"${s['valence']:+.2f}$" for s in segs)
            out.append(f"{ev_name if i == 0 else ''} & {way_name} & {emo} & {evs} & {val} \\\\")
        out.append("\\addlinespace")
    return "\n".join(out[:-1]) + "\n"


def table_did(c: dict) -> str:
    kinds = list(c["cohorts"][0]["did"])
    out = []
    for what in kinds:
        cells = []
        for r in c["cohorts"]:
            cells.append(pct(r["did"][what] / sum(r["did"].values())))
        out.append(f"{what[0].upper() + what[1:]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out) + "\n"


def table_choices(b: dict) -> str:
    kinds = ("research puzzle", "small job", "job that needs waiting", "look at the market", "own project", "diary", "no action", "malformed action")
    out = []
    for emo, name in EMOS:
        for i, arm in enumerate(ARMS):
            if emo != "panic" and arm == "calm":
                continue
            ch = b["part1"]["choices"][emo][arm]
            other = ch["n"] - sum(ch["counts"].get(k, 0) for k in kinds)
            out.append(f"{name if arm == ('calm' if emo == 'panic' else 'mechanism_only') else ''} & {ARM_TEX[arm] if arm != 'calm' else 'Calm (shared control)'} & "
                       + " & ".join(str(ch["counts"].get(k, 0)) for k in kinds) + f" & {other} \\\\")
        out.append("\\addlinespace")
    return "\n".join(out[:-1]) + "\n"


def run(numbers_dir: Path, tex_out: Path | None = None) -> int:
    """Write numbers.json next to the analysis results; with tex_out, also the LaTeX macros and table bodies there."""
    c = json.loads((numbers_dir / "cohorts.json").read_text(encoding="utf-8"))
    b = json.loads((numbers_dir / "bench_b1.json").read_text(encoding="utf-8"))
    n = numbers(c, b)
    (numbers_dir / "numbers.json").write_text(json.dumps(n, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    if tex_out is None:
        return len(n)
    out = tex_out
    out.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by `python -m analysis` from analysis/out/*.json. Do not edit by hand.",
             "\\makeatletter",
             "\\newcommand{\\N}[1]{\\@ifundefined{N@#1}{\\errmessage{Unknown number: #1}}{\\@nameuse{N@#1}}}"]
    lines += [f"\\@namedef{{N@{k}}}{{{v}}}" for k, v in sorted(n.items())]
    lines.append("\\makeatother")
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, body in (("table_cohorts", table_cohorts(c)), ("table_says", table_says(b)), ("table_contrasts", table_contrasts(b)),
                       ("table_form", table_form(b)), ("table_after", table_after(b)), ("table_did", table_did(c)), ("table_choices", table_choices(b)),
                       ("table_choices_empty", table_choices_empty(b))):
        (out / f"{name}.tex").write_text(body, encoding="utf-8")
    return len(n)
