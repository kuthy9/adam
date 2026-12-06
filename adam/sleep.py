"""时间与睡眠。

- 困意由两样东西相加：醒了多久（醒 22 小时攒满，睡 11 小时清空；0.3.5 以前 16 / 8）和昼夜节律（夜里更困）。
- 什么时候睡由它决定，但不困睡不着；什么时候醒由身体决定：困意睡干净了就醒（0.3.5 以前：躺下就能睡，夜里一律睡到天亮）。
  困意满了还硬撑太久，身体会自己昏睡过去。身体的钟点和这两条规则出生时定下。
- 睡够了才整理，一天只整理一次（TIDY_EVERY_H）。整理看的是这一整天：小结、认识和教训、在乎的东西、带到明天的心事、
  “我是谁”的小改动、对明天的预测。然后做梦、夜间疗愈、让久远的细节淡掉。
- 大脑给不出能用的整理就跳过这一次，命照常继续。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import prompts
from .config import BodyConfig, Config
from .genome import Genome
from .intuition import kind_name
from .llm import LLMRequest, LLMUnavailable
from .memory import Memory, when_text
from .selfhood import Self
from .state import Inner, Vitals, clamp


@dataclass
class SleepReport:
    hours: float = 0.0
    consolidated: bool = False
    skipped_reason: str = ""       # nothing（这一天没发生什么）| unparseable（大脑两次都没给出能用的整理）
    #                                 日志里还有一种 recent：离上一次整理不到半天的又一觉，没有去整理（见 TIDY_EVERY_H）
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
    question: str = ""
    dream: str | None = None
    faded: int = 0
    tokens: int = 0
    propositions: list = field(default_factory=list)   # 攒训练数据用：[{text, situation, action, result}]
    lessons_promoted: list = field(default_factory=list)


# 时间与睡眠：困意按真实时间算（醒了多久 + 昼夜节律）；什么时候睡由它定，什么时候醒由身体定；
# 睡够了才整理，整理看的是这一整天。

DAY_START, DAY_END = 6, 22      # 天亮到天黑：这段时间里才会自己醒
NAP_FROM, NAP_UNTIL = 7, 20     # 白天躺下、又不太困，只是小睡
# 一天只整理一次（0.3.6，只对“睡够了就醒”的身体）：离上一次整理不到这么久的又一觉，身体照样睡，不再整理。
# 睡够了就醒以后一夜会睡成两觉（真回路试算：精力 0.35 的个体整觉每天 1.8 次）；每一觉都整理的话，整理的钱花两次，
# “昨天”成了两觉之间醒着的那两个钟头。半天：夜里的第二觉挡得住，熬了一夜上午补觉、晚上再睡的两次都还整理。
TIDY_EVERY_H = 12.0
# 交出去给别人的事：只有它们算得上“违背了我在乎的东西”
DELIVERED = ("sandbox:business", "sandbox:academic", "sandbox:creative", "sandbox:patient", "request_account", "http_api")


def circadian(hour: float) -> float:
    """昼夜节律：凌晨 3 点最困（+0.2），下午 3 点最清醒（-0.2）。"""
    return 0.2 * math.cos(2 * math.pi * (hour - 3.0) / 24.0)


def sleepiness(pressure: float, hour: float) -> float:
    return clamp(pressure + circadian(hour))


def body_of(g: Genome, body: BodyConfig) -> BodyConfig:
    """这个个体的身体：精力足的醒得久、睡得少（居中时就是配置里的数）。"""
    s = clamp(g.t("stamina"))
    return replace(body, awake_hours_to_full=body.awake_hours_to_full * (0.75 + 0.5 * s),
                   sleep_hours_to_clear=body.sleep_hours_to_clear * (1.25 - 0.5 * s))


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


def can_sleep(pressure: float, now_ts: float, tz: str, cfg: BodyConfig) -> bool:
    """躺下睡不睡得着：困意（醒了多久 + 昼夜）要到“想歇”成冲动的线。不困的时候躺下也睡不着。
    c5（0.3.5）：它每天躺下 4–10 次，小睡时困意中位 0.10–0.27——把睡当成跳过一段时间，每天睡 12–13 小时，
    困意从来攒不起来，“困了脑子转不动”那一整块没工作过。"""
    if cfg.can_sleep_at <= 0:
        return True
    now = datetime.fromtimestamp(now_ts, ZoneInfo(tz))
    return sleepiness(pressure, now.hour + now.minute / 60.0) >= cfg.can_sleep_at


def plan_sleep(pressure: float, now_ts: float, tz: str, cfg: BodyConfig) -> float:
    """这一觉身体会睡多久（小时）：困意清得差不多就醒；白天不太困时躺下只是小睡。
    0.3.5 以前（wake_when_rested 关着）夜里不会醒，一律睡到天亮：晚上九十点躺下，不管多不困都睡到早上六点。"""
    lo, hi = cfg.min_sleep_minutes / 60.0, cfg.max_sleep_hours
    now = datetime.fromtimestamp(now_ts, ZoneInfo(tz))
    if NAP_FROM <= now.hour < NAP_UNTIL and pressure < 0.6:
        return max(lo, min(1.5, pressure * cfg.sleep_hours_to_clear * 0.4))
    if cfg.wake_when_rested:
        # 睡到困意清干净。清到 0.1 就醒的话，凌晨昼夜再加 0.2，醒来一个钟头又够得着“睡得着”的线，每晚一两次半小时的觉
        # （审查用真回路试算：夜里不到一小时的觉 7–11 次；清干净以后是 0 次，白天也不带着一截困意）。
        return max(lo, min(hi, max(0.0, pressure) * cfg.sleep_hours_to_clear))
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
                now_ts: float, since_ts: float, system: str, rng=None, dream_chance: float | None = None,
                skip_on: tuple = (LLMUnavailable,)) -> SleepReport:
    """睡够了才做的整理：这一天的小结、认识和教训、在乎的东西、带到明天的心事、“我是谁”的小改动、
    对明天的预测；然后做梦、夜间疗愈、让久远的细节淡掉。大脑给不出能用的整理就跳过，命照常继续。
    skip_on：大脑这时候出不来的那几种情况（服务不可用、本月花费到上限）。遇到就跳过整理，身体照样睡。"""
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
        rep.skipped_reason = "unparseable"
        try:
            for attempt_prompt, budget in ((prompt, 1200), (prompts.consolidate_retry_prompt(day, lines), 500)):
                got, res = mind.think(LLMRequest(kind="consolidate", system=system, prompt=attempt_prompt,
                                                 max_tokens=budget, context=ctx, thinking=False))
                rep.tokens += res.input_tokens + res.output_tokens
                if isinstance(got, dict) and isinstance(got.get("day"), str) and got["day"].strip():
                    data, rep.skipped_reason = got, ""
                    break
        except skip_on:
            rep.skipped_reason = "unavailable"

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
            same = _idx(item.get("same_as"), len(value_texts))
            if same is not None:   # 编号指的是给大脑看的那张单子；单子在整理过程中会变，所以按原来的那句话去认
                text = value_texts[same]
            how = self_.propose_value(text, day, costly)
            rep.values.append({"text": text, "how": how, "costly": costly})
        for item in _items(data, "betrayed", 2):
            if not isinstance(item, dict):
                continue
            vi, ei = _idx(item.get("value"), len(values_before)), _idx(item.get("event"), len(events))
            if vi is None or ei is None:
                continue
            v, e = values_before[vi], events[ei]
            kind = str(e["kind"] or "")
            # 只有交出去给别人的事才算得上违背；看、读、记、想不算（c5：8 次里 5 次指的是看市场、读网页、写日记）。
            # 心事里说清是哪件事：c5-d 不知道指的是哪一单，在日记里琢磨，那篇日记又被判成一次违背。
            if not (kind in DELIVERED or kind.split(":")[0] in DELIVERED):   # http_api:某个服务 也算
                continue
            if e.get("source", "act") != "act":   # 不是它自己做的事（作品被人买走）不算
                continue
            deed = str(e.get("obs") or e["text"] or "").strip()[:50]
            said = f"我做了违背「{v.text}」的事：{kind_name(kind)}——{deed}"
            self_.open_concern(said, kind, 0.5 + 0.3 * v.weight, "regret", tick)
            rep.betrayed.append({"value": v.text, "event": e["id"], "text": said, "kind": kind})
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
    if len(pool) >= 2 and rng.random() < chance and rep.skipped_reason != "unavailable":
        a, b = rng.sample(pool, 2)
        try:
            got, res = mind.think(LLMRequest(kind="dream", system=system,
                                             prompt=prompts.inner_dream(a["text"], b["text"]),
                                             max_tokens=200, context={}, thinking=False))
            rep.tokens += res.input_tokens + res.output_tokens
        except skip_on:
            got = None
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
    a.word, a.felt, a.absorbed = "", 0.0, 0.0   # 睡前的那股滋味、那阵投入，睡一觉就过去了
    # 细节会淡：执念越强的个体留得越多。
    rep.faded = memory.fade(now_ts, cfg.memory.fade_after_days, 0.6 - 0.4 * genome.t("obsession"))
    return rep
