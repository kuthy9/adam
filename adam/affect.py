"""情感：对事情的评价，不是固定的加减分。

底色只有两个量：心情好坏（valence）和唤起高低（arousal）。具体的感觉词由评价给出。
一件事引起多强的情感 = 它碰到了哪个需要或哪件在乎的事 × 利害多大 × 有多意外。
利害按它自己的处境算：一笔钱相当于它几天的开销。意料之中的失败几乎不引起情感。

情绪还改变脑子怎么转：清醒程度（适度紧张最清醒，慌过临界点就想不清）、热度（眼前压过长远多少）、
此刻的滋味（怕的时候往坏处想，气的时候往好处想）、快慢。同样的情绪能把它推多远，看性格里的“冲动”。
不按名字模拟激素；慢的那一层就是长期紧张、困意和健康。全部由框架计算，不调用模型。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .genome import Genome
from .intuition import DISLIKE, LIKE
from .needs import IMPULSE_AT
from .state import Affect, Inner, clamp

BASELINE_AROUSAL = 0.3
FELT = 0.12   # 评价强到这个程度才“有感觉”：留下感觉词，让它绷紧一点
MAX_HOURS = 24.0
HALF_LIFE_H = 1.0      # 一种滋味、一阵投入，大约多久退掉一半
KNEE_SPAN = 0.2        # 过了临界点再绷紧这么多，清醒程度降到底
CLARITY_FLOOR = 0.2
# 此刻的滋味分四族，各自把事情染成什么颜色（对“有没有把握”的感觉偏多少）
FAMILY = {"发慌": "怕", "憋屈": "气", "泄气": "蔫", "失望": "蔫", "得意": "顺", "踏实": "顺", "松了口气": "顺",
          "痛快": "顺", "底气": "顺"}
TINT = {"怕": -0.15, "气": 0.15, "蔫": -0.075, "顺": 0.075}
SETTLED = ("踏实", "松了口气", "底气")   # 安稳的感觉：心情变好，但不让它绷紧
ANSWERS = ("新鲜", "痛快", "底气")       # 一个需要响着的时候被回应了的感觉：强度只看那个需要缺了多少


@dataclass
class Appraisal:
    strength: float   # 0…1
    sign: int         # +1 好事，-1 坏事
    word: str         # 感觉词；太弱时为空
    taste: float = 0.0  # 这件事本身有多好受 / 难受（0…1，方向看 sign）。不看意外不意外：做熟了的事照样有滋味


def _sens(g: Genome, sleepiness: float) -> float:
    """敏感度 × 缺觉放大（缺觉时情绪更容易失控）。"""
    deprived = max(0.0, sleepiness - 0.6) * 2.0
    return (0.5 + g.t("sensitivity")) * (1.0 + g.gain("sleepdep_emotion") * deprived)


def baseline_valence(g: Genome) -> float:
    b = g.emotion_baseline
    return clamp(float(b.get("joy", 0.5)) - float(b.get("anxiety", 0.3)), -1.0, 1.0)


def appraise(*, g: Genome, ok: bool, usd: float, burn_per_day: float, survival_gap: float, touched_gap: float,
             value_stake: float, expected: float, novelty: float, blocked: bool, sleepiness: float,
             strain: float = 0.0, bored: float | None = None, own: bool = False, cooped: float = 0.0,
             earned: bool = False, unproven: float = 0.0) -> Appraisal:
    """usd：这件事牵涉的钱（挣到的，或没挣到的）；burn_per_day：它现在每天的开销；
    touched_gap：这件事碰到的那个需要的缺口；value_stake：它和在乎的东西、心事有多相关（0…1）；
    expected：做之前的预感；strain：长期紧张——紧张久了，好事带来的高兴会变淡（最多打六折）；
    bored：求新的缺口。“新鲜”有多强看的是它有多闷，不看这件事碰到了哪个需要（不给就照 touched_gap 算）；
    own：这件事是不是它自己起意的；cooped：自主的缺口。憋着的时候按自己的意思做成一件事，“痛快”。
    earned：这件事有没有拿到钱（有人认）；unproven：胜任的缺口。想做成一件像样的事的时候做成了一件有人认的，有了“底气”。"""
    ap = _appraise(g=g, ok=ok, usd=usd, burn_per_day=burn_per_day, survival_gap=survival_gap,
                   touched_gap=touched_gap, value_stake=value_stake, expected=expected, novelty=novelty,
                   blocked=blocked, sleepiness=sleepiness, bored=touched_gap if bored is None else bored,
                   own=own, cooped=cooped, earned=earned, unproven=unproven)
    if ap.sign > 0 and strain > 0 and ap.word not in ANSWERS:   # 需要被回应了的感觉不打折：不然钱紧的时候这几个需要解不掉
        dull = 1.0 - 0.4 * clamp(strain) * g.gain("strain_mind")
        ap.strength *= dull
        ap.taste *= dull
        if ap.strength < FELT:
            ap.word = ""
    return ap


def _appraise(*, g: Genome, ok: bool, usd: float, burn_per_day: float, survival_gap: float, touched_gap: float,
              value_stake: float, expected: float, novelty: float, blocked: bool, sleepiness: float,
              bored: float, own: bool = False, cooped: float = 0.0, earned: bool = False,
              unproven: float = 0.0) -> Appraisal:
    sens = _sens(g, sleepiness)
    days = abs(float(usd)) / max(float(burn_per_day), 0.01)
    stakes = max(0.08, min(1.0, days / 2.0) * (0.5 + clamp(survival_gap)), clamp(value_stake))
    relevance = 0.4 + 0.6 * clamp(touched_gap)
    surprise = abs(clamp(expected) - (1.0 if ok else 0.0))
    # 情感的强度：利害（钱、在乎的东西）× 有多意外。
    strength = clamp(sens * relevance * stakes * (0.1 + 0.9 * surprise) * 2.2)
    # 这件事做起来本身的滋味：只看它和在乎的东西有多相关，不看意外不意外，也不算钱——
    # 拿到钱松的那口气是另一回事，不等于喜欢这份活。
    taste = clamp(sens * relevance * max(0.08, clamp(value_stake)))
    sign = 1 if ok else -1
    if blocked:
        sting = clamp(0.35 * sens * relevance)
        return Appraisal(max(strength, sting), -1, "憋屈", max(taste, sting))
    # 三样“一个需要响着的时候，回应它的事才有感觉”的评价（0.3.5）。强度只看那个需要缺了多少：不经过利害和意外，
    # 也不乘敏感、不看困不困——所以够得上的线对谁都是 0.48，落在成冲动的线（0.35）上面：缺口先涨成冲动，
    # 再轮到一件回应它的事来解；不闷、不憋着的时候做同样的事没有感觉，做得再多也不动账。个体的差别在缺口涨得多快。
    best, word = strength, ""
    if ok and novelty > 0.6:   # 没见过的东西：闷的时候才觉得新鲜
        # 按求新的缺口算，不按这件事碰到的那个需要（0.3.4）。没有底：原来是 0.4 + 0.6 × 闷，不闷的时候也够得上，
        # 一新鲜就把求新清零——c4 里求新 0 / 8 / 0 / 0% 的时刻在响。
        fresh = clamp(0.25 * novelty * clamp(bored))
        if fresh > best:
            best, word = fresh, "新鲜"
    if ok and own:             # 自己起意的事做成了：憋着的时候才觉得痛快（和被拦下的“憋屈”成对）
        free = clamp(0.25 * clamp(cooped))
        if free > best:
            best, word = free, "痛快"
    if ok and earned:          # 做成了一件有人认的事（拿到了钱）：想做成一件像样的事的时候，有了底气
        # 没有这一条，心事不顶着以后胜任只涨不落（审查用真的框架代码回放 c4：c4-c 两天半到 0.99）——
        # 做成挣钱的活碰到的是“生存”，胜任的缺口原来不进任何评价。看一眼、记一笔不算：那是 c3 的老毛病。
        sure = clamp(0.25 * clamp(unproven))
        if sure > best:
            best, word = sure, "底气"
    if word:
        return Appraisal(best, 1, word if best >= FELT else "", max(taste, best))
    if strength < FELT:
        return Appraisal(strength, sign, "", taste)
    if ok:
        word = "松了口气" if survival_gap > 0.6 else ("得意" if expected < 0.5 or strength > 0.5 else "踏实")
    else:
        word = "发慌" if survival_gap > 0.6 and strength > 0.3 else ("失望" if surprise > 0.6 else "泄气")
    return Appraisal(strength, sign, word, taste)


def unease(g: Genome, sleepiness: float) -> Appraisal:
    """做了擦边的事：规则感越强越别扭。"""
    return Appraisal(clamp(0.3 * (1.0 - g.t("rule_bending")) * _sens(g, sleepiness)), -1, "别扭")


def apply(a: Affect, ap: Appraisal, g: Genome | None = None) -> None:
    """够强的评价才“有感觉”：改变心情、让它绷紧（踏实和松了口气除外）、留下感觉词和这种滋味的强度。
    不痛不痒的小事（包括意料之中的失败）不引起情感，只改变预感——否则一连串小事会把心情越堆越高。
    给了基因的话，有感觉的好事还会让长期紧张消退一点：紧张 → 想不清 → 做砸 → 更紧张，得有个出路。"""
    if ap.strength < FELT:
        return
    room = min(1.0, 1.0 - a.valence * ap.sign)   # 已经很好（很糟）的时候，再好（再糟）一点动得少
    a.valence = clamp(a.valence + ap.sign * ap.strength * 0.7 * room, -1.0, 1.0)
    # 让它绷紧一下——安稳的感觉除外（0.3.5）。这一笔是按次数的：c3 里让它绷紧的量 21–54% 来自“踏实”，
    # 一连串做成的小事把它堆到想不清；钱紧以后每单做成的活都有感觉，会更甚。
    if ap.word not in SETTLED or (g is not None and g.gain("settle") <= 0):
        a.arousal = clamp(a.arousal + ap.strength * 0.6)
    if ap.word:
        a.word, a.felt = ap.word, max(ap.strength, a.felt if a.word == ap.word else 0.0)
    if g is not None and ap.sign > 0:
        a.strain = clamp(a.strain - g.gain("undo") * 0.1 * ap.strength)


# --- 情绪怎么改变脑子怎么转 ---

def knee(g: Genome) -> float:
    """绷紧到多少就开始想不清。居中的个体 0.7，最冲动的 0.55，最沉得住气的 0.85。"""
    return 0.7 + 0.3 * (0.5 - clamp(g.t("impulsive")))


def clarity(inner: Inner, g: Genome, sleepiness: float) -> float:
    """此刻有多清醒（0…1）：绷紧在临界点以前不影响，过了就急剧下降；困、长期紧张、健康差再打折扣。
    投入的时候困的折扣减半；被磨着的时候更累。"""
    a, v = inner.affect, inner.vitals
    over = clamp((a.arousal - knee(g)) / KNEE_SPAN) * g.gain("wound_clarity")
    wound = 1.0 - (1.0 - CLARITY_FLOOR) * clamp(over)
    fatigue = clamp(clamp((sleepiness - 0.5) / 0.5) * clamp(1.0 - 0.5 * a.absorbed, 0.5, 1.5))
    worn = 1.0 - 0.4 * clamp(a.strain) * g.gain("strain_mind")
    return wound * (1.0 - 0.5 * fatigue) * (0.6 + 0.4 * clamp(v.health)) * worn


def heat(inner: Inner, g: Genome) -> float:
    """心里有多“热”（0…1.5）：越热，眼前的东西越响，远的东西越轻。来自绷紧和长期紧张，按“冲动”放大或缩小。"""
    a = inner.affect
    raw = clamp((a.arousal - 0.5) / 0.4 + 0.3 * clamp(a.strain) * g.gain("strain_mind"))
    return raw * (0.5 + clamp(g.t("impulsive"))) * g.gain("heat")


def stance(a: Affect) -> tuple[str, float]:
    """此刻是哪一种滋味、有多强：怕、气、蔫、顺，或者没有。有具体的感觉词时看感觉词，否则看心情。"""
    if a.felt >= FELT and a.word in FAMILY:
        return FAMILY[a.word], clamp(a.felt * 2.0)
    if a.valence < -0.3:
        return ("怕" if a.arousal > 0.55 else "蔫"), clamp(-a.valence)
    if a.valence > 0.25:
        return "顺", clamp(a.valence)
    return "", 0.0


def tilt(a: Affect, g: Genome | None = None) -> float:
    """此刻的滋味把“有没有把握”的感觉偏多少：怕和蔫往坏处想，气和顺往好处想。只改感觉，不改账本。"""
    who, how = stance(a)
    return TINT.get(who, 0.0) * how * (g.gain("tint") if g is not None else 1.0)


def tempo(inner: Inner, g: Genome) -> float:
    """念头的快慢（乘在间隔上）：绷紧时来得快，最快一半；蔫的时候慢，最慢一倍半。"""
    a = inner.affect
    who, how = stance(a)
    if a.arousal > 0.5:
        pace = 1.0 - 0.5 * clamp((a.arousal - 0.5) / 0.4) * min(1.0, 0.5 + clamp(g.t("impulsive")))
    else:
        pace = 1.0 + 0.5 * how if who == "蔫" else 1.0
    return 1.0 + (pace - 1.0) * g.gain("tempo")


def engage(inner: Inner, g: Genome, e: float, pushed: bool) -> str:
    """刚做的这件事有多带劲（e，-1…1），pushed：做的时候最响的冲动是不是钱。

    带劲的事：投入进去。没劲、又是被钱逼着做的事：被磨着，哪怕这件事做成了、挣到了钱。没人逼着做的没劲的事
    不算磨。这里只记下“此刻有多投入”；投入和磨对长期紧张、对“自主”的缺口的影响按时间算（见 settle），
    不按做了几件事算——不然念头越密，影响越大。返回 "absorbed" | "grind" | ""。"""
    a = inner.affect
    e *= g.gain("passion")
    if e >= LIKE:
        a.absorbed = clamp(max(a.absorbed, e), -1.0, 1.0)
        return "absorbed"
    if e <= DISLIKE and pushed:
        a.absorbed = clamp(min(a.absorbed, e), -1.0, 1.0)
        return "grind"
    return ""


# 每个需要缺着的滋味不一样。DRAG：把心情往下拉多少；WIND：让它绷紧多少。
# 钱快没了、老是碰壁、处处被拦，让它绷紧；闷和困只让它蔫——所以光是无聊不会伤身体。
DRAG = {"survival": 1.0, "competence": 0.8, "autonomy": 0.8, "rest": 0.6, "novelty": 0.6}
WIND = {"survival": 1.0, "competence": 0.6, "autonomy": 0.6}


def need_pressure(needs: dict) -> tuple[float, float]:
    """一直缺着的需要压在心情上的分量：（往下拉多少，绷紧多少），都是 0…1。缺口没到变成冲动的程度不算。"""
    over = {k: clamp((float(v) - IMPULSE_AT) / (1.0 - IMPULSE_AT)) for k, v in needs.items()}
    return (max([DRAG.get(k, 0.6) * x for k, x in over.items()] + [0.0]),
            max([WIND.get(k, 0.0) * x for k, x in over.items()] + [0.0]))


def tension(a: Affect) -> float:
    """此刻有多紧张（0…1）：又绷着、心情又差。长期紧张按它来攒，没有一条“过了线才算”的线——
    不然在线附近晃的那种日子，再久也攒不下来。只是闷（不绷）不算紧张。"""
    return clamp((a.arousal - 0.4) / 0.25) * clamp(-a.valence / 0.4)


STEP_H = 0.25   # 长的间隔按一刻钟一段地过


def settle(inner: Inner, g: Genome, hours: float) -> None:
    """时间流逝：心情和唤起慢慢回到底色；长期紧张损耗健康，健康差时恢复得慢。

    底色不是固定的：有一个需要一直缺着（缺到成了冲动），心情就往下走；缺的是钱、是做不成事、是被拦着，
    人还会绷着。所以忍着是有代价的——缺口照常变大，心情照常变差。

    长的间隔一小段一小段地过：吓了一跳之后等 8 小时，是绷紧半小时再平静七个半小时，不是绷紧 8 小时。"""
    hours = max(0.0, min(float(hours), MAX_HOURS))
    steps = max(1, math.ceil(hours / STEP_H - 1e-9))
    for _ in range(steps):
        _settle(inner, g, hours / steps)


def _settle(inner: Inner, g: Genome, hours: float) -> None:
    a, v = inner.affect, inner.vitals
    fade = 0.5 ** (hours / HALF_LIFE_H)
    lived = (1.0 - fade) * HALF_LIFE_H / math.log(2.0)   # 投入（或被磨）在这一段里一边退一边起作用：合起来相当于多少小时
    drag, wind = need_pressure(inner.needs)
    tense = tension(a)
    tough = clamp(g.t("resilience"))   # 韧性：缓过来的快慢、长期紧张伤身体的程度
    wear = hours * (0.1 * tense - 0.05 * (1.0 - tense))   # 越紧张攒得越快；不紧张时慢慢消退
    if a.absorbed > 0:      # 投入在带劲的事里：紧张消退得更快
        wear -= g.gain("undo") * 0.1 * a.absorbed * lived
    elif a.absorbed < 0:    # 被没劲又不得不做的事磨着：紧张上升，“自主”的缺口变大
        wear += 0.15 * -a.absorbed * lived
        inner.needs["autonomy"] = clamp(inner.needs.get("autonomy", 0.0)
                                        + 0.15 * -a.absorbed * lived * (0.5 + clamp(g.t("independence"))))
    a.strain = clamp(a.strain + wear)
    if a.strain > 0.3:
        v.health = clamp(v.health - g.gain("stress_health") * 0.01 * hours * a.strain * (1.5 - tough))
    elif a.valence > 0 and a.strain < 0.1:
        v.health = clamp(v.health + 0.002 * hours)
    k = 0.35 * (0.5 + g.gain("baseline_return")) * (0.5 + 0.5 * v.health) * (0.5 + tough)
    rate = 1.0 - math.exp(-hours * k)
    a.valence = clamp(a.valence + (baseline_valence(g) - 0.7 * drag - a.valence) * rate, -1.0, 1.0)
    # 绷紧的劲儿退得比心情快得多：半小时左右退掉一半
    a.arousal = clamp(a.arousal + (BASELINE_AROUSAL + 0.35 * wind - a.arousal)
                      * (1.0 - math.exp(-hours * k * 4.0)))
    a.felt, a.absorbed = a.felt * fade, a.absorbed * fade
    if a.felt < FELT / 2:   # 退到感觉不到了
        a.word, a.felt = "", 0.0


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
