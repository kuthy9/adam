"""情感：对事情的评价，不是固定的加减分。

底色只有两个量：心情好坏（valence）和唤起高低（arousal）。具体的感觉词由评价给出。
一件事引起多强的情感 = 它碰到了哪个需要或哪件在乎的事 × 利害多大 × 有多意外。
利害按它自己的处境算：一笔钱相当于它几天的开销。意料之中的失败几乎不引起情感。
全部由框架计算，不调用模型。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .genome import Genome
from .needs import IMPULSE_AT
from .state import Affect, Inner, clamp

BASELINE_AROUSAL = 0.3
FELT = 0.12   # 评价强到这个程度才“有感觉”：留下感觉词，让它绷紧一点
MAX_HOURS = 24.0


@dataclass
class Appraisal:
    strength: float   # 0…1
    sign: int         # +1 好事，-1 坏事
    word: str         # 感觉词；太弱时为空


def _sens(g: Genome, sleepiness: float) -> float:
    """敏感度 × 缺觉放大（缺觉时情绪更容易失控）。"""
    deprived = max(0.0, sleepiness - 0.6) * 2.0
    return (0.5 + g.t("sensitivity")) * (1.0 + g.gain("sleepdep_emotion") * deprived)


def baseline_valence(g: Genome) -> float:
    b = g.emotion_baseline
    return clamp(float(b.get("joy", 0.5)) - float(b.get("anxiety", 0.3)), -1.0, 1.0)


def appraise(*, g: Genome, ok: bool, usd: float, burn_per_day: float, survival_gap: float, touched_gap: float,
             value_stake: float, expected: float, novelty: float, blocked: bool, sleepiness: float) -> Appraisal:
    """usd：这件事牵涉的钱（挣到的，或没挣到的）；burn_per_day：它现在每天的开销；
    touched_gap：这件事碰到的那个需要的缺口；value_stake：它和在乎的东西、心事有多相关（0…1）；
    expected：做之前的预感。"""
    sens = _sens(g, sleepiness)
    days = abs(float(usd)) / max(float(burn_per_day), 0.01)
    stakes = max(0.08, min(1.0, days / 2.0) * (0.5 + clamp(survival_gap)), clamp(value_stake))
    relevance = 0.4 + 0.6 * clamp(touched_gap)
    surprise = abs(clamp(expected) - (1.0 if ok else 0.0))
    strength = clamp(sens * relevance * stakes * (0.1 + 0.9 * surprise) * 2.2)
    sign = 1 if ok else -1
    if blocked:
        return Appraisal(max(strength, clamp(0.35 * sens * relevance)), -1, "憋屈")
    if ok and novelty > 0.6:   # 没见过的东西：越闷的时候越觉得新鲜
        fresh = clamp(0.25 * novelty * sens * relevance)
        if fresh > strength:
            return Appraisal(fresh, 1, "新鲜" if fresh >= FELT else "")
    if strength < FELT:
        return Appraisal(strength, sign, "")
    if ok:
        word = "松了口气" if survival_gap > 0.6 else ("得意" if expected < 0.5 or strength > 0.5 else "踏实")
    else:
        word = "发慌" if survival_gap > 0.6 and strength > 0.3 else ("失望" if surprise > 0.6 else "泄气")
    return Appraisal(strength, sign, word)


def unease(g: Genome, sleepiness: float) -> Appraisal:
    """做了擦边的事：规则感越强越别扭。"""
    return Appraisal(clamp(0.3 * (1.0 - g.t("rule_bending")) * _sens(g, sleepiness)), -1, "别扭")


def apply(a: Affect, ap: Appraisal) -> None:
    """够强的评价才“有感觉”：改变心情、让它绷紧、留下感觉词。
    不痛不痒的小事（包括意料之中的失败）不引起情感，只改变预感——否则一连串小事会把心情越堆越高。"""
    if ap.strength < FELT:
        return
    room = min(1.0, 1.0 - a.valence * ap.sign)   # 已经很好（很糟）的时候，再好（再糟）一点动得少
    a.valence = clamp(a.valence + ap.sign * ap.strength * 0.7 * room, -1.0, 1.0)
    a.arousal = clamp(a.arousal + ap.strength * 0.6)
    if ap.word:
        a.word = ap.word


# 每个需要缺着的滋味不一样。DRAG：把心情往下拉多少；WIND：让它绷紧多少。
# 钱快没了、老是碰壁、处处被拦，让它绷紧；闷和困只让它蔫——所以光是无聊不会伤身体。
DRAG = {"survival": 1.0, "competence": 0.8, "autonomy": 0.8, "rest": 0.6, "novelty": 0.6}
WIND = {"survival": 1.0, "competence": 0.6, "autonomy": 0.6}


def need_pressure(needs: dict) -> tuple[float, float]:
    """一直缺着的需要压在心情上的分量：（往下拉多少，绷紧多少），都是 0…1。缺口没到变成冲动的程度不算。"""
    over = {k: clamp((float(v) - IMPULSE_AT) / (1.0 - IMPULSE_AT)) for k, v in needs.items()}
    return (max([DRAG.get(k, 0.6) * x for k, x in over.items()] + [0.0]),
            max([WIND.get(k, 0.0) * x for k, x in over.items()] + [0.0]))


def settle(inner: Inner, g: Genome, hours: float) -> None:
    """时间流逝：心情和唤起慢慢回到底色；长期紧张损耗健康，健康差时恢复得慢。

    底色不是固定的：有一个需要一直缺着（缺到成了冲动），心情就往下走；缺的是钱、是做不成事、是被拦着，
    人还会绷着。所以忍着是有代价的——缺口照常变大，心情照常变差。"""
    hours = max(0.0, min(float(hours), MAX_HOURS))
    a, v = inner.affect, inner.vitals
    drag, wind = need_pressure(inner.needs)
    tense = a.valence < -0.3 and a.arousal > 0.55
    a.strain = clamp(a.strain + hours * (0.1 if tense else -0.05))
    if a.strain > 0.3:
        v.health = clamp(v.health - g.gain("stress_health") * 0.01 * hours * a.strain)
    elif a.valence > 0 and a.strain < 0.1:
        v.health = clamp(v.health + 0.002 * hours)
    k = 0.35 * (0.5 + g.gain("baseline_return")) * (0.5 + 0.5 * v.health)
    rate = 1.0 - math.exp(-hours * k)
    a.valence = clamp(a.valence + (baseline_valence(g) - 0.7 * drag - a.valence) * rate, -1.0, 1.0)
    # 绷紧的劲儿退得比心情快得多：半小时左右退掉一半
    a.arousal = clamp(a.arousal + (BASELINE_AROUSAL + 0.35 * wind - a.arousal)
                      * (1.0 - math.exp(-hours * k * 4.0)))
    if rate > 0.5:
        a.word = ""


def mood_text(a: Affect) -> str:
    """把底色说成感觉，不带数字。"""
    v, r = a.valence, a.arousal
    if v > 0.4 and r > 0.55:
        base = "有点兴奋"
    elif v > 0.25:
        base = "心情不错"
    elif v < -0.4 and r > 0.55:
        base = "心里发紧"
    elif v < -0.4:
        base = "低落"
    elif v < -0.15:
        base = "有点闷"
    elif r > 0.7:
        base = "静不下来"
    else:
        base = "平静"
    return f"{base}（还带着刚才的{a.word}）" if a.word else base
