"""融合第一层：身体和情绪直接改变它怎么想，而不是写成数字告诉它。

就像激素不给大脑发消息，而是改变大脑怎么运转：
- 困、累 → 想得短，想不起事（token 上限和回忆条数变少）
- 焦虑 → 视野变窄（放进上下文的东西变少，联想不再扩散）
- 好奇、心情好 → 视野变宽（回忆更多）
- 重要时刻 → 停下来认真想（打开思考模式，按重要程度选力度）

这里只改思考的条件，不改它能做什么、不替它选。
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import PhysiologyConfig
from .genome import Genome
from .state import SharedState, clamp


@dataclass
class ThinkingParams:
    max_tokens: int
    recall_k: int
    context_items: int
    spread: bool
    thinking: bool
    effort: str | None


def thinking_params(state: SharedState, genome: Genome, cfg: PhysiologyConfig, important: bool,
                    dying: bool = False) -> ThinkingParams:
    e = state.emotion
    gain = genome.gain("mood_breadth")
    fatigue = clamp((state.body.sleepiness - 0.5) / 0.5)
    narrow = gain * clamp((e.anxiety - 0.5) / 0.5)
    widen = gain * clamp(e.valence()) * e.curiosity
    max_tokens = max(200, round(cfg.base_max_tokens * (1 - 0.6 * fatigue)))
    recall_k = max(1, round(cfg.base_recall_k * (1 - 0.5 * fatigue) * (1 - 0.6 * narrow) * (1 + 0.6 * widen)))
    context_items = max(2, round(cfg.base_context * (1 - 0.6 * narrow)))
    thinking = important or dying
    effort = "max" if dying else ("high" if important else None)
    if thinking:
        max_tokens += cfg.thinking_extra_tokens  # DeepSeek 的 token 上限包含思考过程
    return ThinkingParams(max_tokens, recall_k, context_items, narrow < 0.5, thinking, effort)


def feelings(state: SharedState, runway_days: float | None) -> str:
    """把身体和情绪翻译成感觉。不出现任何数字。"""
    b, e = state.body, state.emotion
    parts = []
    if runway_days is not None:
        if runway_days < 3:
            parts.append("钱快撑不住了，心里发慌")
        elif runway_days < 14:
            parts.append("钱开始紧了")
        elif runway_days < 60:
            parts.append("钱还够花一阵")
        else:
            parts.append("钱很宽裕")
    if b.sleepiness > 0.8:
        parts.append("眼皮很沉，脑子转不动")
    elif b.sleepiness > 0.5:
        parts.append("有点累")
    if e.anxiety > 0.7:
        parts.append("心里很不踏实")
    elif e.anxiety > 0.5:
        parts.append("有点焦虑")
    if e.joy > 0.7:
        parts.append("心情很好")
    if e.boredom > 0.6:
        parts.append("闷得慌，想找点新鲜的")
    if e.curiosity > 0.7:
        parts.append("对什么都好奇")
    if b.health < 0.5:
        parts.append("身体不太对劲")
    return "；".join(parts) or "身体和心情都还平稳"


_TRAITS = {
    "curiosity": ("你不太容易被新东西吸引", "你天生容易对新东西着迷"),
    "risk": ("你做事求稳，不爱冒险", "你敢冒险，愿意赌一把"),
    "obsession": ("你放得下，不太执着", "你一旦想做什么就很难放下"),
    "patience": ("你没什么耐心，想早点看到回报", "你很有耐心，能等很久"),
    "sensitivity": ("你情绪不太容易起伏", "你很敏感，情绪容易被触动"),
    "rule_bending": ("你很守规矩", "你愿意在规则的边缘试探"),
}


def temperament(genome: Genome) -> str:
    """性格写成文字，不写数字。只写明显偏高或偏低的特质。"""
    lines = []
    for name, (low, high) in _TRAITS.items():
        v = genome.t(name)
        if v < 0.35:
            lines.append(low)
        elif v > 0.65:
            lines.append(high)
    d = genome.t("desperation")
    if d > 0.3:
        lines.append("被逼到绝境时你倾向孤注一掷")
    elif d < -0.3:
        lines.append("被逼到绝境时你倾向退缩")
    pt = genome.interest_axes.get("people_things", 0.0)
    di = genome.interest_axes.get("data_ideas", 0.0)
    if pt < -0.3:
        lines.append("比起东西，你更容易被人吸引")
    elif pt > 0.3:
        lines.append("比起人，你更容易被东西和机制吸引")
    if di < -0.3:
        lines.append("你喜欢具体的数据和事实")
    elif di > 0.3:
        lines.append("你喜欢抽象的想法")
    return "；".join(lines) or "你的性格没有特别突出的地方"
