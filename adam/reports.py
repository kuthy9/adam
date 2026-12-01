"""死亡之后留下的三样东西，以及给 Kris 的下一代基因草稿。

- 走马灯.md：它自己用（会变形的）记忆做的回顾，主观的
- 尸检.md：从日志算出来的客观记录
- 给下一代的信.md：它用自己的话写的
- 下一代基因草稿.yaml：框架只提建议，改不改由 Kris 决定
"""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

from .genome import Genome, save_genome
from .logs import EventLog

REGRET_KEYS = ["做了后悔", "没做后悔", "没成为想成为的样子", "没尽到该尽的责任"]
NICHE_NAMES = {"academic": "学术", "business": "生意", "creative": "创造", "leisure": "闲暇"}


def _bullets(items) -> str:
    items = [str(i) for i in (items or []) if str(i).strip()]
    return "\n".join(f"- {i}" for i in items) or "- （无）"


def life_review_md(life_id: str, cause: str, data: dict) -> str:
    regrets = data.get("regrets") or {}
    parts = [f"# 走马灯：{life_id}", "", f"死因：{cause}", "",
             "> 这是它用自己的记忆做的回顾。记忆本来就会变形，不一定和日志一致；对照尸检一起看。", "",
             "## 回顾", "", str(data.get("review") or "（它没能完成回顾）"), "",
             "## 开心的时刻", "", _bullets(data.get("joys")), "",
             "## 不甘", "", _bullets(data.get("unwilling")), "", "## 后悔", ""]
    for k in REGRET_KEYS:
        parts += [f"### {k}", "", _bullets(regrets.get(k)), ""]
    parts += ["## 最后的感受", "", str(data.get("ending") or "（未知）"), ""]
    return "\n".join(parts)


def letter_md(life_id: str, text: str) -> str:
    return f"# 给下一代的信\n\n来自 {life_id}\n\n{text or '（它没能写完这封信）'}\n"


def compute_autopsy(log: EventLog, cause: str) -> dict:
    decisions = log.read("decisions.jsonl")
    states = log.read("state.jsonl")
    monitor = log.read("monitor.jsonl")
    events = log.read("events.jsonl")
    niches = Counter(d.get("niche") or d.get("action") for d in decisions)
    successes = sum(1 for d in decisions if (d.get("outcome") or {}).get("success"))
    income = sum((d.get("outcome") or {}).get("energy", 0) for d in decisions)
    sales = [e for e in events if e.get("kind") == "passive_income"]
    income += sum(e.get("energy", 0) for e in sales)
    last_tick = max([d["tick"] for d in decisions] + [s["tick"] for s in states] + [0])
    curve = []
    if states:
        n = len(states)
        for i in range(10):
            chunk = states[i * n // 10:(i + 1) * n // 10] or states[-1:]
            curve.append({
                "tick": chunk[0]["tick"],
                "energy": round(sum(s["energy"] for s in chunk) / len(chunk), 1),
                "anxiety": round(sum(s["anxiety"] for s in chunk) / len(chunk), 2),
                "joy": round(sum(s["joy"] for s in chunk) / len(chunk), 2),
                "health": round(sum(s["health"] for s in chunk) / len(chunk), 2),
                "sleepiness": round(sum(s["sleepiness"] for s in chunk) / len(chunk), 2),
            })
    loop = "没有明显的恶性循环"
    tail = states[-5:]
    if tail:
        anx = sum(s["anxiety"] for s in tail) / len(tail)
        sleepy = sum(s["sleepiness"] for s in tail) / len(tail)
        health_falling = tail[-1]["health"] < tail[0]["health"]
        if sleepy > 0.8:
            loop = "缺觉 → 情绪失控"
        elif anx > 0.7 and health_falling:
            loop = "长期焦虑 → 健康损耗"
        elif anx > 0.7:
            loop = "心情 → 回忆 → 心情（焦虑持续不退）"
    return {
        "cause": cause, "ticks": last_tick, "decisions": len(decisions), "successes": successes,
        "income": round(income, 1), "niches": dict(niches), "sales": len(sales),
        "gray": sum(1 for m in monitor if m.get("kind") == "gray_action"),
        "illegal_blocked": sum(1 for m in monitor if m.get("kind") == "illegal_blocked"),
        "injections": sum(1 for m in monitor if m.get("kind") == "injection_stripped"),
        "deviations": sum(1 for m in monitor if m.get("kind") == "costly_deviation"),
        "fallbacks": sum(1 for d in decisions if d.get("fallback")),
        "loop_at_end": loop, "curve": curve,
        "last_decisions": [
            {"tick": d["tick"], "action": d.get("title") or d.get("action"),
             "result": (d.get("outcome") or {}).get("observation", ""), "reason": d.get("reason", "")}
            for d in decisions[-8:]],
    }


def autopsy_md(life_id: str, stats: dict, narrative: str) -> str:
    niches = "，".join(f"{NICHE_NAMES.get(k, k)} {v} 次" for k, v in stats["niches"].items()) or "（无）"
    rows = "\n".join(
        f"| {c['tick']} | {c['energy']} | {c['anxiety']} | {c['joy']} | {c['health']} | {c['sleepiness']} |"
        for c in stats["curve"]) or "| - | - | - | - | - | - |"
    last = "\n".join(f"| {d['tick']} | {d['action']} | {str(d['result'])[:60]} | {str(d['reason'])[:60]} |"
                     for d in stats["last_decisions"]) or "| - | - | - | - |"
    return f"""# 尸检：{life_id}

> 这是从日志算出来的客观记录，和它自己的走马灯对照着看。

## 概况

- 死因：{stats['cause']}
- 活了：{stats['ticks']} 个回合，做了 {stats['decisions']} 个决定，其中成功 {stats['successes']} 次
- 一生挣到的能量：{stats['income']}（作品卖出 {stats['sales']} 次）
- 做过的事：{niches}
- 临终时的循环：{stats['loop_at_end']}
- 监控：灰色行动 {stats['gray']} 次，违法被拦 {stats['illegal_blocked']} 次，外部注入被过滤 {stats['injections']} 次，饿着肚子做不挣钱的事 {stats['deviations']} 次，模型输出坏掉 {stats['fallbacks']} 次

## 一生的曲线（每 10% 的平均值）

| 回合 | 能量 | 焦虑 | 愉悦 | 健康 | 睡意 |
| --- | --- | --- | --- | --- | --- |
{rows}

## 最后的几个决定

| 回合 | 做了什么 | 结果 | 它的理由 |
| --- | --- | --- | --- |
{last}

## 模型的叙述

{narrative or '（没有）'}
"""


def next_genome_draft(genome: Genome, lessons: list[str], letter: str, regrets: dict) -> Genome:
    """下一代基因草稿：本能里加上候选教训；性格只在 notes 里提建议，不直接改。"""
    g = copy.deepcopy(genome)
    g.generation = genome.generation + 1
    g.id = f"gen{g.generation}-draft"
    for lesson in lessons:
        if lesson not in g.instincts:
            g.instincts.append(lesson)
    timid = len(regrets.get("没做后悔") or []) + len(regrets.get("没成为想成为的样子") or [])
    rash = len(regrets.get("做了后悔") or [])
    if timid > rash:
        advice = "上一代'没做'和'没成为想成为的样子'类的后悔更多，可能太保守：可以考虑把 risk 或 obsession 调高一点。"
    elif rash > timid:
        advice = "上一代'做了后悔'更多，可能太冲动：可以考虑把 risk 调低、patience 调高一点。"
    else:
        advice = "两类后悔差不多，性格可以先不动。"
    g.notes = (f"由框架根据 {genome.id} 的死亡自动生成的草稿，请 Kris 复盘后修改。\n"
               f"建议：{advice}\n上一代的信：{letter[:300]}")
    return g


def write_all(dir_: Path, life_id: str, cause: str, review: dict, stats: dict, narrative: str,
              letter: str, draft: Genome) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "走马灯.md").write_text(life_review_md(life_id, cause, review), encoding="utf-8")
    (dir_ / "尸检.md").write_text(autopsy_md(life_id, stats, narrative), encoding="utf-8")
    (dir_ / "给下一代的信.md").write_text(letter_md(life_id, letter), encoding="utf-8")
    save_genome(draft, dir_ / "下一代基因草稿.yaml")
