"""身体与情绪之间的循环（加速器和刹车）。

框架只施加压力，不替它做决定：这里只改数值，不选择行动。
每条循环的强度来自基因里的 loop_gains，不同个体因此有不同的反应。
"""

from __future__ import annotations

from .genome import Genome
from .state import SharedState, clamp

EVENTS = {"success", "failure", "surprise", "novelty", "repetition", "big_win"}


def _intensity(state: SharedState, g: Genome) -> float:
    """情绪反应强度：敏感度 × 缺觉放大（缺觉 → 情绪失控）。"""
    s = 0.5 + g.t("sensitivity")
    deprivation = max(0.0, state.body.sleepiness - 0.5) * 2
    return s * (1 + g.gain("sleepdep_emotion") * deprivation)


def apply_events(state: SharedState, g: Genome, events: list[str]) -> None:
    e = state.emotion
    k = _intensity(state, g)
    for ev in events:
        if ev == "success":
            e.joy += 0.15 * k
            e.anxiety -= 0.05 * k
            e.anxiety -= g.gain("undo") * 0.3 * e.anxiety  # 撤销效应：越焦虑，一次成功拉回得越多
        elif ev == "big_win":
            e.joy += 0.3 * k
            e.anxiety -= 0.1 * k
            e.anxiety -= g.gain("undo") * 0.5 * e.anxiety
        elif ev == "failure":
            e.anxiety += 0.12 * k
            e.joy -= 0.08 * k
        elif ev == "surprise":
            e.curiosity += 0.05
            e.anxiety += 0.04 * k
        elif ev == "novelty":
            e.curiosity += 0.08
            e.boredom -= 0.1
        elif ev == "repetition":
            e.boredom += 0.06
            e.curiosity -= 0.02
        e.clamp()


def tick_loops(state: SharedState, g: Genome, sleepiness_rate: float = 0.0,
               runway_days: float | None = None) -> None:
    """每个醒着的念头之后跑一次：饥饿、长期焦虑、回归基线、睡意累积。"""
    b, e = state.body, state.emotion
    # 饥饿的声音：钱能撑的天数越少越响，但不接管决策
    if runway_days is not None and runway_days < 14:
        e.anxiety += 0.01 * (14 - max(runway_days, 0.0)) / 14
    # 长期焦虑 → 健康损耗；放松时慢慢恢复
    if e.anxiety > 0.6:
        b.health -= g.gain("stress_health") * 0.004 * (e.anxiety - 0.6) / 0.4
    elif e.anxiety < 0.3:
        b.health += 0.001
    b.health = clamp(b.health)
    # 回归基线（刹车）
    rate = g.gain("baseline_return") * 0.05
    for name, base in g.emotion_baseline.items():
        cur = getattr(e, name)
        setattr(e, name, cur + (base - cur) * rate)
    e.clamp()
    b.sleepiness = clamp(b.sleepiness + sleepiness_rate)


def death_cause(self_share: float, crush_share: float = 0.5) -> str:
    """钱用完时的死因：最近花的钱里，花在"维持自己"上的比例够高，就是被自己的历史压垮。"""
    return "被自己的历史压垮" if self_share >= crush_share else "饿死"
