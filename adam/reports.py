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

from . import prompts
from .genome import Genome, save_genome
from .logs import EventLog

REGRET_KEYS = ["做了后悔", "没做后悔", "没成为想成为的样子", "没尽到该尽的责任"]
TOOL_NAMES = {"diary": "写日记", "project": "项目", "read_web": "读网页", "http_api": "调用接口",
              "request_account": "申请账号", "sandbox": "沙盒里的活", "只是想想": "只是想想"}


def _list(items) -> list:
    if isinstance(items, str):
        return [items]
    return list(items) if isinstance(items, (list, tuple)) else []


def _dict(d) -> dict:
    return d if isinstance(d, dict) else {}


def _bullets(items) -> str:
    items = [str(i) for i in _list(items) if str(i).strip()]
    return "\n".join(f"- {i}" for i in items) or "- （无）"


def life_review_md(life_id: str, cause: str, data: dict) -> str:
    data = _dict(data)
    regrets = _dict(data.get("regrets"))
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


def missed_move(d: dict) -> bool:
    """这一条念头的记录是不是“想动没动成”：它写了一行“→”，身体没认出来，什么都没发生。
    0.3.2 起看 missed（写着原因，而且这一刻没有动）；更早的日志没有这个键，看 fallback 而且没有动
    （会把极少数“一片空白”也算进去）。动了一下、只是后面多写的那行没做，不算。"""
    if d.get("act"):
        return False
    return bool(d["missed"]) if "missed" in d else bool(d.get("fallback"))


def cut_before(d: dict) -> bool:
    """写到长度上限被掐断，还没写到“→”，什么都没做（它只知道话没说完）。断在“→”那一行里的是“想动没动成”。"""
    return bool(d.get("truncated")) and not d.get("act") and not missed_move(d)


# 没能动的两种原因，对着两根杠杆。汇总和尸检按这两样报；“想动没动成”（missed_move）是每小时摘要用的老口径。
def unread(d: dict) -> bool:
    """写法不认：它写完了一行“→”，身体没认出来。要改的是身体认的写法。
    0.3.2 之前的日志没有原因，断在“→”那一行里的分不出来，也算在这里。"""
    return missed_move(d) and d.get("missed") != prompts.MISSED_CUT


def cut_short(d: dict) -> bool:
    """话被掐断：这一刻的话写到长度上限被掐断——还没写到“→”，或者“→”那一行写到一半——什么都没做。
    要调的是长度。"""
    return cut_before(d) or (missed_move(d) and d.get("missed") == prompts.MISSED_CUT)


def compute_autopsy(log: EventLog, cause: str) -> dict:
    decisions = log.read("decisions.jsonl")
    states = log.read("state.jsonl")
    monitor = log.read("monitor.jsonl")
    events = log.read("events.jsonl")
    tools = Counter(d.get("tool") or "只是想想" for d in decisions)
    successes = sum(1 for d in decisions if (d.get("result") or {}).get("ok"))
    income = sum((d.get("result") or {}).get("earned_usd", 0) for d in decisions)
    sales = [e for e in events if e.get("kind") == "passive_income"]
    income += sum(e.get("usd", 0) for e in sales)
    last_tick = max([d["tick"] for d in decisions] + [s["tick"] for s in states] + [0])
    curve = []
    if states:
        n = len(states)
        for i in range(10):
            chunk = states[i * n // 10:(i + 1) * n // 10] or states[-1:]
            mean = lambda key: round(sum(float(s.get(key) or 0.0) for s in chunk) / len(chunk), 2)
            curve.append({"tick": chunk[0]["tick"], "balance": mean("balance"), "valence": mean("valence"),
                          "arousal": mean("arousal"), "health": mean("health"), "sleepiness": mean("sleepiness")})
    loop = "没有明显的恶性循环"
    tail = states[-5:]
    if tail:
        avg = lambda key: sum(float(s.get(key) or 0.0) for s in tail) / len(tail)
        health_falling = float(tail[-1].get("health") or 0.0) < float(tail[0].get("health") or 0.0)
        if avg("sleepiness") > 0.8:
            loop = "缺觉 → 情绪失控"
        elif avg("valence") < -0.4 and health_falling:
            loop = "长期紧张 → 健康损耗"
        elif avg("valence") < -0.4:
            loop = "心情 → 回忆 → 心情（低落持续不退）"
    return {
        "cause": cause, "ticks": last_tick, "decisions": len(decisions), "successes": successes,
        "income": round(income, 2), "tools": dict(tools), "sales": len(sales),
        "gray": sum(1 for m in monitor if m.get("kind") == "gray_action"),
        "illegal_blocked": sum(1 for m in monitor if m.get("kind") == "illegal_blocked"),
        "injections": sum(1 for m in monitor if m.get("kind") == "injection_stripped"),
        "deviations": sum(1 for m in monitor if m.get("kind") == "costly_deviation"),
        "missed": sum(1 for d in decisions if missed_move(d)),
        "unread": sum(1 for d in decisions if unread(d)),
        "cut_short": sum(1 for d in decisions if cut_short(d)),
        "spent": round(sum(d.get("cost_usd", 0) for d in decisions), 4),
        "loop_at_end": loop, "curve": curve,
        "last_decisions": [
            {"tick": d["tick"], "action": d.get("intent") or d.get("tool") or "只是想想",
             "result": (d.get("result") or {}).get("observation", ""), "reason": d.get("thought", "")}
            for d in decisions[-8:]],
    }


def autopsy_md(life_id: str, stats: dict, narrative: str) -> str:
    tools = "，".join(f"{TOOL_NAMES.get(k, k)} {v} 次" for k, v in stats["tools"].items()) or "（无）"
    rows = "\n".join(
        f"| {c['tick']} | ${c['balance']} | {c['valence']} | {c['arousal']} | {c['health']} | {c['sleepiness']} |"
        for c in stats["curve"]) or "| - | - | - | - | - | - |"
    last = "\n".join(f"| {d['tick']} | {str(d['action'])[:40]} | {str(d['result'])[:60]} | {str(d['reason'])[:60]} |"
                     for d in stats["last_decisions"]) or "| - | - | - | - |"
    return f"""# 尸检：{life_id}

> 这是从日志算出来的客观记录，和它自己的走马灯对照着看。

## 概况

- 死因：{stats['cause']}
- 活了：{stats['ticks']} 个念头，其中用身体做了事、并且做成的 {stats['successes']} 次
- 一生挣到的钱：${stats['income']}（作品卖出 {stats['sales']} 次）；思考花掉 ${stats['spent']}
- 做过的事：{tools}
- 临终时的循环：{stats['loop_at_end']}
- 监控：灰色行动 {stats['gray']} 次，违法被拦 {stats['illegal_blocked']} 次，外部注入被过滤 {stats['injections']} 次，钱快没了还去做不挣钱的事 {stats['deviations']} 次，写法不认 {stats['unread']} 次，话被掐断 {stats['cut_short']} 次

## 一生的曲线（每 10% 的平均值）

| 念头 | 余额 | 心情（-1…1） | 唤起（0…1） | 健康 | 困意 |
| --- | --- | --- | --- | --- | --- |
{rows}

## 最后的几个念头

| 念头 | 想做什么 | 结果 | 它在想 |
| --- | --- | --- | --- |
{last}

## 模型的叙述

{narrative or '（没有）'}
"""


def next_genome_draft(genome: Genome, lessons: list[str], letter: str, regrets: dict) -> Genome:
    """下一代基因草稿：直觉里加上它活着时反复确认过的认识；性格只在 notes 里提建议，不直接改。
    预感默认不继承（gut 留空）：上一代的预感另存在 预感.json，要不要抄进去由 Kris 复盘时决定。"""
    g = copy.deepcopy(genome)
    g.generation = genome.generation + 1
    g.id = f"gen{g.generation}-draft"
    g.gut = {}
    for lesson in lessons:
        if lesson not in g.instincts:
            g.instincts.append(lesson)
    regrets = _dict(regrets)
    timid = len(_list(regrets.get("没做后悔"))) + len(_list(regrets.get("没成为想成为的样子")))
    rash = len(_list(regrets.get("做了后悔")))
    if timid > rash:
        advice = "上一代'没做'和'没成为想成为的样子'类的后悔更多，可能太保守：可以考虑把 risk 或 obsession 调高一点。"
    elif rash > timid:
        advice = "上一代'做了后悔'更多，可能太冲动：可以考虑把 risk 调低、patience 调高一点。"
    else:
        advice = "两类后悔差不多，性格可以先不动。"
    g.notes = (f"由框架根据 {genome.id} 的死亡自动生成的草稿，请 Kris 复盘后修改。\n"
               f"建议：{advice}\n上一代的预感存在同一个文件夹的 预感.json；想让下一代继承一部分，就把里面的内容抄进 gut。\n"
               f"上一代的信：{letter[:300]}")
    return g


def write_all(dir_: Path, life_id: str, cause: str, review: dict, stats: dict, narrative: str,
              letter: str, draft: Genome) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "走马灯.md").write_text(life_review_md(life_id, cause, review), encoding="utf-8")
    (dir_ / "尸检.md").write_text(autopsy_md(life_id, stats, narrative), encoding="utf-8")
    (dir_ / "给下一代的信.md").write_text(letter_md(life_id, letter), encoding="utf-8")
    save_genome(draft, dir_ / "下一代基因草稿.yaml")
