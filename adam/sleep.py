"""睡眠：减重、挑着留、写反思、做梦、夜间疗愈。

- 把醒着时的经历压缩成"核心 + 情绪"，由模型判断它们之间的关系（意义连边）。
- 只有在多次睡眠里反复出现的教训，才写进它的自述（第三层）。
- 从旁观者角度问自己一个问题（元认知）。
- 做梦：把两段不相干的记忆随机重组，碰出低可信度的"灵感"。
- 夜间疗愈：近期记忆的情绪强度下降，焦虑下降。
- 修剪：记忆节点降回上限，代谢回到可持续水平。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import prompts
from .config import Config
from .genome import Genome
from .llm import LLMRequest
from .memory import MemoryGraph
from .state import SharedState, clamp

PROMOTE_AFTER = 2  # 一条教训至少在两次睡眠里出现，才写进自述


@dataclass
class SleepReport:
    compressed: int = 0
    lessons_promoted: list = field(default_factory=list)
    question: str = ""
    dream: str | None = None
    pruned: int = 0
    tokens: int = 0
    propositions: list = field(default_factory=list)  # [{text, situation, action, result}]，攒训练数据用
    # v3
    hours: float = 0.0
    consolidated: bool = False
    skipped_reason: str = ""       # nothing（这一天没发生什么）| unparseable（大脑两次都没给出能用的整理）
    day: int = 0
    day_text: str = ""
    insights: list = field(default_factory=list)
    known: list = field(default_factory=list)       # 这一次累计到两次、成为“我知道的事”的
    values: list = field(default_factory=list)      # [{text, how, costly}]
    values_faded: list = field(default_factory=list)
    carried: list = field(default_factory=list)
    betrayed: list = field(default_factory=list)    # [{value, event}]
    story_changed: bool = False
    prediction: dict | None = None                  # {day, most, unsure}
    chapter: str | None = None
    faded: int = 0


def run_sleep(mind, genome: Genome, state: SharedState, memory: MemoryGraph, cfg: Config,
              tick: int, last_sleep_tick: int) -> SleepReport:
    report = SleepReport()
    recent = [n for n in memory.recent(12) if n.tick >= last_sleep_tick]
    recent.reverse()  # 按时间顺序
    lesson_nodes = memory._rows("kind='lesson' AND layer=2")
    lessons = [n.text for n in lesson_nodes]
    self_texts = [n.text for n in memory.layer3()]
    system = prompts.system_prompt(genome, self_texts)

    data, res = mind.think(LLMRequest(kind="sleep", system=system,
                                      prompt=prompts.sleep_prompt([n.text for n in recent], lessons, self_texts),
                                      max_tokens=900, context={"recent": [n.text for n in recent]},
                                      thinking=False))
    report.tokens += res.input_tokens + res.output_tokens
    data = data if isinstance(data, dict) else {}
    props = data.get("propositions") if isinstance(data.get("propositions"), list) else []
    lessons_out = data.get("lessons") if isinstance(data.get("lessons"), list) else []

    for p in props:
        if not isinstance(p, dict) or not str(p.get("text", "")).strip():
            continue
        src = recent[p["link_to_recent"]] if isinstance(p.get("link_to_recent"), int) \
            and 0 <= p["link_to_recent"] < len(recent) else None
        nid = memory.add(str(p["text"])[:300], str(p.get("kind", "semantic")), tick,
                         importance=0.6, valence=src.valence if src else 0.0,
                         intensity=(src.intensity * 0.7) if src else 0.0, layer=2, source="sleep")
        if src is not None:
            memory.link(src.id, nid, str(p.get("relation", "grounding")), 0.8)
        report.compressed += 1
        report.propositions.append({"text": str(p["text"])[:300],
                                    **{k: str(p.get(k) or "")[:300] for k in ("situation", "action", "result")}})

    for item in lessons_out[:2]:
        same = item.get("same_as") if isinstance(item, dict) else None
        if isinstance(same, str) and same.strip().isdigit():
            same = int(same.strip())
        text = str(item.get("text", "") if isinstance(item, dict) else item).strip()[:200]
        if isinstance(same, int) and not isinstance(same, bool) and 1 <= same <= len(lesson_nodes):
            # 和已有的某条教训是同一个意思：给那一条计数，用它原来的说法
            text = lesson_nodes[same - 1].text
        if not text:
            continue
        nid, count = memory.bump_lesson(text, tick)
        if count >= PROMOTE_AFTER:
            node = memory.get(nid)
            if node and node.layer < 3:
                memory.promote(nid)
                report.lessons_promoted.append(text)

    question = data.get("question")
    question = question.strip()[:300] if isinstance(question, str) else ""
    if question:
        memory.add(f"我问自己：{question}", "semantic", tick, importance=0.5, layer=2, source="metacognition")
        report.question = question

    # 做梦：好奇心越强，越可能做梦
    rng = random.Random(f"dream-{genome.id}-{tick}")
    pool = memory._rows("layer < 3")
    if len(pool) >= 2 and rng.random() < state.emotion.curiosity * 0.5:
        a, b = rng.sample(pool, 2)
        ddata, dres = mind.think(LLMRequest(kind="dream", system=system, prompt=prompts.dream_prompt(a.text, b.text),
                                            max_tokens=200, context={}, thinking=False))
        report.tokens += dres.input_tokens + dres.output_tokens
        idea = (ddata or {}).get("idea") if isinstance(ddata, dict) else ""
        idea = idea.strip()[:300] if isinstance(idea, str) else ""
        if idea:
            memory.add(f"梦里冒出的想法：{idea}", "idea", tick, importance=0.2, layer=2, source="dream")
            report.dream = idea

    # 夜间疗愈
    heal = genome.gain("sleep_heal")
    memory.soften(heal * 0.5, since_tick=last_sleep_tick)
    e = state.emotion
    e.anxiety -= heal * 0.4 * e.anxiety
    e.boredom -= 0.1
    e.clamp()

    # 愿意忘掉多少由性格决定：执念越强，越舍不得遗忘，记忆越重
    cap = int(cfg.body.max_memory_nodes * (0.5 + genome.t("obsession")))
    report.pruned = memory.prune(cap)
    state.body.sleepiness = 0.0
    state.body.awake_ticks = 0
    state.body.health = clamp(state.body.health + 0.01)
    return report


# ---------------------------------------------------------------- v3
# 时间与睡眠：困意按真实时间算（醒了多久 + 昼夜节律）；什么时候睡由它定，什么时候醒由身体定；
# 睡够了才整理，整理看的是这一整天。

import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .config import BodyConfig
from .intuition import kind_name
from .memory import Memory, when_text
from .selfhood import Self
from .state import Inner, Vitals

DAY_START, DAY_END = 6, 22      # 天亮到天黑：这段时间里才会自己醒
NAP_FROM, NAP_UNTIL = 7, 20     # 白天躺下、又不太困，只是小睡


def circadian(hour: float) -> float:
    """昼夜节律：凌晨 3 点最困（+0.2），下午 3 点最清醒（-0.2）。"""
    return 0.2 * math.cos(2 * math.pi * (hour - 3.0) / 24.0)


def sleepiness(pressure: float, hour: float) -> float:
    return clamp(pressure + circadian(hour))


def awake(v: Vitals, hours: float, cfg: BodyConfig) -> None:
    """醒着过了这么久：困意上涨；满了以后记下又硬撑了多久。"""
    hours = max(0.0, float(hours))
    room = (1.0 - v.sleep_pressure) * cfg.awake_hours_to_full
    if hours <= room:
        v.sleep_pressure = clamp(v.sleep_pressure + hours / cfg.awake_hours_to_full)
    else:
        v.sleep_pressure = 1.0
        v.overtime_h += hours - room


def must_collapse(v: Vitals, cfg: BodyConfig) -> bool:
    """困意满了还硬撑得太久：身体自己昏睡过去。这是身体的极限，不算替它做决定。"""
    return v.sleep_pressure >= 1.0 and v.overtime_h >= cfg.collapse_after_hours


def rested(v: Vitals, hours: float, cfg: BodyConfig) -> None:
    v.sleep_pressure = clamp(v.sleep_pressure - max(0.0, hours) / cfg.sleep_hours_to_clear)
    v.overtime_h = 0.0
    v.health = clamp(v.health + 0.01 * min(1.0, hours / cfg.sleep_hours_to_clear))


def plan_sleep(pressure: float, now_ts: float, tz: str, cfg: BodyConfig) -> float:
    """这一觉身体会睡多久（小时）：困意清得差不多、天也亮了就醒；白天不太困时躺下只是小睡。"""
    lo, hi = cfg.min_sleep_minutes / 60.0, cfg.max_sleep_hours
    now = datetime.fromtimestamp(now_ts, ZoneInfo(tz))
    if NAP_FROM <= now.hour < NAP_UNTIL and pressure < 0.6:
        return max(lo, min(1.5, pressure * cfg.sleep_hours_to_clear * 0.4))
    wake = now + timedelta(hours=max(0.0, pressure - 0.1) * cfg.sleep_hours_to_clear)
    if not DAY_START <= wake.hour < DAY_END:
        dawn = wake.replace(hour=DAY_START, minute=0, second=0, microsecond=0)
        wake = dawn + timedelta(days=1) if wake.hour >= DAY_END else dawn
    return max(lo, min(hi, (wake - now).total_seconds() / 3600.0))


def _idx(x, n: int) -> int | None:
    """大脑写的编号（从 1 开始）→ 列表下标；不合法就是 None。"""
    if isinstance(x, str) and x.strip().isdigit():
        x = int(x.strip())
    if isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= n:
        return x - 1
    return None


def _items(data: dict, key: str, limit: int) -> list:
    v = data.get(key)
    return list(v)[:limit] if isinstance(v, list) else []


def consolidate(mind, genome: Genome, inner: Inner, memory: Memory, self_: Self, cfg: Config, *, tick: int,
                now_ts: float, since_ts: float, system: str, rng=None, dream_chance: float | None = None
                ) -> SleepReport:
    """睡够了才做的整理：这一天的小结、认识和教训、在乎的东西、带到明天的心事、“我是谁”的小改动、
    对明天的预测；然后做梦、夜间疗愈、让久远的细节淡掉。大脑给不出能用的整理就跳过，命照常继续。"""
    rep = SleepReport()
    rng = rng or random.Random(f"sleep-{genome.id}-{tick}")
    tz = memory.tz
    day = rep.day = memory.day_of(now_ts - 6 * 3600)   # 过了半夜才睡，也算在刚过完的那一天
    events = memory.episodes(since_ts=since_ts)
    events = sorted(sorted(events, key=lambda e: e["intensity"] + 0.5 * e["novelty"] + 0.3 * e["costly"],
                           reverse=True)[:cfg.memory.max_day_events], key=lambda e: (e["ts"], e["id"]))
    kinds = list(dict.fromkeys(e["kind"] for e in events if e["kind"]))
    known_rows = [k for k in memory.knowledge() if k["type"] in ("lesson", "insight")][-20:]
    value_texts = self_.numbered()
    values_before = list(self_.values)
    chapters = memory.chapters()
    last_end = chapters[-1]["day_end"] if chapters else 0
    ask_chapter = day - last_end >= cfg.memory.chapter_every_days
    lines = [f"（{when_text(e['ts'], now_ts, tz)}）{e['text']}" for e in events]

    data = None
    if not events:
        rep.skipped_reason = "nothing"
    else:
        prompt = prompts.consolidate_prompt(day, lines, [kind_name(k) for k in kinds],
                                            [k["text"] for k in known_rows], value_texts, memory.story(), ask_chapter)
        ctx = {"events": lines, "kinds": kinds, "ask_chapter": ask_chapter}
        for attempt_prompt, budget in ((prompt, 1200), (prompts.consolidate_retry_prompt(day, lines), 500)):
            got, res = mind.think(LLMRequest(kind="consolidate", system=system, prompt=attempt_prompt,
                                             max_tokens=budget, context=ctx, thinking=False))
            rep.tokens += res.input_tokens + res.output_tokens
            if isinstance(got, dict) and isinstance(got.get("day"), str) and got["day"].strip():
                data = got
                break
        if data is None:
            rep.skipped_reason = "unparseable"

    if data is not None:
        rep.consolidated = True
        rep.day_text = data["day"].strip()[:400]
        old = next((d["text"] for d in memory.days() if d["day"] == day), "")
        valence = sum(e["valence"] for e in events) / len(events)
        memory.write_day(day, (old + rep.day_text)[:800], valence, now_ts)
        for item in _items(data, "insights", 3):
            item = {"text": item} if isinstance(item, str) else item
            if not isinstance(item, dict) or not str(item.get("text") or "").strip():
                continue
            ki, same = _idx(item.get("about"), len(kinds)), _idx(item.get("same_as"), len(known_rows))
            type_ = item.get("type") if item.get("type") in ("lesson", "insight") else "insight"
            kid, count = memory.bump_knowledge(str(item["text"]).strip()[:200], kinds[ki] if ki is not None else "",
                                               type_, tick, known_rows[same]["id"] if same is not None else None)
            text = known_rows[same]["text"] if same is not None else str(item["text"]).strip()[:200]
            rep.insights.append({"id": kid, "text": text, "count": count})
            if count == 2:
                rep.known.append(text)
        for item in _items(data, "values", 2):
            if not isinstance(item, dict) or not str(item.get("text") or "").strip():
                continue
            because = [_idx(b, len(events)) for b in item.get("because") or []] if isinstance(item.get("because"), list) else []
            costly = any(b is not None and events[b]["costly"] for b in because)
            text = str(item["text"]).strip()[:120]
            how = self_.propose_value(text, day, costly, (_idx(item.get("same_as"), len(value_texts)) or 0) + 1
                                      if _idx(item.get("same_as"), len(value_texts)) is not None else None)
            rep.values.append({"text": text, "how": how, "costly": costly})
        for item in _items(data, "betrayed", 2):
            if not isinstance(item, dict):
                continue
            vi, ei = _idx(item.get("value"), len(values_before)), _idx(item.get("event"), len(events))
            if vi is None or ei is None:
                continue
            v = values_before[vi]
            self_.open_concern(f"我做了违背「{v.text}」的事", events[ei]["kind"], 0.5 + 0.3 * v.weight, "regret", tick)
            rep.betrayed.append({"value": v.text, "event": events[ei]["id"]})
        for text in _items(data, "carry", 3):
            if isinstance(text, str) and text.strip():
                self_.open_concern(text.strip()[:200], "", 0.6, "carried", tick)
                rep.carried.append(text.strip()[:200])
        story = data.get("self")
        if isinstance(story, str) and story.strip() and story.strip() != memory.story():
            memory.write_story(story.strip()[:600], tick, day)
            rep.story_changed = True
        predict = data.get("predict") if isinstance(data.get("predict"), dict) else None
        if predict is not None:
            most, unsure = _idx(predict.get("most"), len(kinds)), _idx(predict.get("unsure"), len(kinds))
            rep.prediction = {"day": day + 1, "most": kinds[most] if most is not None else None,
                              "unsure": kinds[unsure] if unsure is not None else None}
        chapter = data.get("chapter") if ask_chapter and isinstance(data.get("chapter"), dict) else None
        if chapter and str(chapter.get("title") or "").strip():
            rep.chapter = str(chapter["title"]).strip()[:60]
            memory.write_chapter(rep.chapter, str(chapter.get("text") or "").strip()[:400], last_end + 1, day)
        question = data.get("question")
        if isinstance(question, str) and question.strip():
            rep.question = question.strip()[:300]
            memory.bump_knowledge(f"我问自己：{rep.question}", "", "question", tick)
        rep.propositions = [{"text": e["text"], "situation": when_text(e["ts"], now_ts, tz), "action": "",
                             "result": ""} for e in events if e["source"] == "act"]
        rep.propositions.append({"text": rep.day_text, "situation": f"第 {day} 天", "action": "", "result": ""})
        rep.lessons_promoted = list(rep.known)
    rep.values_faded = self_.fade_values(day)
    self_.new_day(rep.day_text)

    # 做梦：好奇心越强、越闷，越可能做梦。两段不相干的记忆碰在一起。
    pool = memory.episodes()
    chance = (0.5 * genome.t("curiosity") + 0.2 * inner.needs.get("novelty", 0.0)) if dream_chance is None \
        else dream_chance
    if len(pool) >= 2 and rng.random() < chance:
        a, b = rng.sample(pool, 2)
        got, res = mind.think(LLMRequest(kind="dream", system=system, prompt=prompts.inner_dream(a["text"], b["text"]),
                                         max_tokens=200, context={}, thinking=False))
        rep.tokens += res.input_tokens + res.output_tokens
        idea = got.get("idea") if isinstance(got, dict) else None
        if isinstance(idea, str) and idea.strip():
            rep.dream = idea.strip()[:300]
            memory.bump_knowledge(f"梦里冒出的想法：{rep.dream}", "", "idea", tick)

    # 夜间疗愈：近期记忆的情绪强度下降，心情回到底色附近，长期紧张松一些。
    heal = genome.gain("sleep_heal")
    memory.soften(heal * 0.5, since_ts)
    a = inner.affect
    base = clamp(float(genome.emotion_baseline.get("joy", 0.5)) - float(genome.emotion_baseline.get("anxiety", 0.3)),
                 -1.0, 1.0)
    a.valence = clamp(a.valence + (base - a.valence) * heal * 0.6, -1.0, 1.0)
    a.arousal = clamp(a.arousal + (0.3 - a.arousal) * 0.5)
    a.strain = clamp(a.strain * (1.0 - heal * 0.5))
    a.word = ""
    # 细节会淡：执念越强的个体留得越多。
    rep.faded = memory.fade(now_ts, cfg.memory.fade_after_days, 0.6 - 0.4 * genome.t("obsession"))
    return rep
