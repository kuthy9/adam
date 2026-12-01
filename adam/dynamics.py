"""身体与情绪之间的循环（加速器和刹车）。

框架只施加压力，不替它做决定：这里只改数值，不选择行动。
每条循环的强度来自基因里的 loop_gains，不同个体因此有不同的反应。
"""

from __future__ import annotations

from .config import EnergyConfig
from .genome import Genome
from .state import SharedState, clamp

EVENTS = {"success", "failure", "surprise", "novelty", "repetition", "big_win"}


def basal_parts(memory_nodes: float, cfg: EnergyConfig, asleep: bool, health: float = 1.0) -> tuple[float, float]:
    """返回（身体部分, 记忆部分）的基础代谢。健康越差，维持身体越贵。"""
    body = (cfg.basal_asleep if asleep else cfg.basal_awake) * (2.0 - clamp(health))
    return body, memory_nodes * cfg.per_memory_node


def basal_cost(memory_nodes: float, cfg: EnergyConfig, asleep: bool, health: float = 1.0) -> float:
    body, mem = basal_parts(memory_nodes, cfg, asleep, health)
    return body + mem


def metabolize(state: SharedState, cost: float) -> None:
    state.body.energy -= cost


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


def tick_loops(state: SharedState, g: Genome, sleepiness_rate: float = 0.0) -> None:
    """每个醒着的回合跑一次：饥饿、长期焦虑、回归基线、睡意累积。"""
    b, e = state.body, state.emotion
    # 饥饿的声音：能量越低越响，但不接管决策
    if b.energy < 30:
        e.anxiety += 0.01 * (30 - max(b.energy, 0)) / 30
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


def death_cause(state: SharedState, memory_share: float, crush_share: float = 0.5) -> str | None:
    if state.body.energy > 0:
        return None
    return "被自己的历史压垮" if memory_share >= crush_share else "饿死"
