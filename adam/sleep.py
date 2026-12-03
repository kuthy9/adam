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
