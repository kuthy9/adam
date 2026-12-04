"""需要：会自己变大的缺口。

五个缺口：生存、休息、胜任、自主、新奇（“归属”留到多个体阶段）。
缺口大了只产生一种“想……”的冲动，去争“此刻”的位置；它从不直接决定行动。
全部由框架计算，不调用模型，所以换一个大脑，这些缺口原样还在。
"""

from __future__ import annotations

from dataclasses import dataclass

from .genome import Genome
from .state import NEEDS, clamp

IMPULSE_AT = 0.35       # 缺口到这个程度才变成冲动
RUNWAY_HORIZON = 14.0   # 钱能撑的天数少于它，生存的缺口开始张开（“求稳”居中时；7 … 21 天）
MAX_HOURS = 24.0        # 一次最多按这么多小时算（机器停了很久，不能一下子全压上来）


@dataclass
class Impulse:
    need: str
    strength: float
    text: str


_TEXT = {
    "survival": ("钱在变少，想挣点钱", "钱快撑不住了，得马上弄到钱"),
    "rest": ("有点困，想歇一歇", "困得睁不开眼，想睡"),
    "competence": ("想做成一件像样的事", "一直没做成什么，憋着一股劲想证明自己行"),
    "autonomy": ("想做一件自己想做的事", "总被推着走，想按自己的意思来一次"),
    "novelty": ("有点闷，想看点没见过的东西", "闷得慌，什么新鲜的都想去碰一碰"),
}

_SERVES = (
    ("sandbox:business", "survival"), ("sandbox:academic", "survival"), ("sandbox:patient", "survival"),
    ("http_api", "survival"),
    ("sandbox:leisure", "novelty"), ("sandbox:look", "novelty"), ("read_web", "novelty"),
    ("sandbox:creative", "autonomy"), ("project", "autonomy"), ("diary", "autonomy"),
    ("sleep", "rest"), ("wait", "rest"),
)


def serves(kind: str) -> str | None:
    """这一类事主要在回应哪个需要（只用来记日志：它跟着哪个冲动走了，或者没跟）。"""
    for prefix, need in _SERVES:
        if (kind or "").startswith(prefix):
            return need
    return None


def weight(g: Genome, trait: str) -> float:
    """一个“看重多少”的特质变成倍数：0 → 0.5 倍，0.5 → 1 倍（框架原来的数），1 → 1.5 倍。"""
    return 0.5 + clamp(g.t(trait))


def horizon(g: Genome | None = None) -> float:
    """钱还能撑多少天，它就开始慌。越求稳，越早。"""
    return RUNWAY_HORIZON * (weight(g, "security") if g is not None else 1.0)


def survival_gap(runway_days: float | None, g: Genome | None = None) -> float:
    if runway_days is None:  # 还看不出钱能撑多久
        return 0.15
    days = horizon(g)
    return clamp((days - max(0.0, runway_days)) / days)


def passive(needs: dict, g: Genome, hours: float, runway_days: float | None, sleepiness: float) -> None:
    """时间流逝：生存和休息直接跟着身体走；另外三个缺口自己慢慢变大。"""
    hours = max(0.0, min(float(hours), MAX_HOURS))
    restless = 1.5 - g.t("patience")  # 耐心差的，没回报时烦得快
    needs["survival"] = survival_gap(runway_days, g)
    needs["rest"] = clamp(sleepiness)
    needs["competence"] = clamp(needs.get("competence", 0.0) + 0.010 * hours * restless * weight(g, "ambition"))
    needs["autonomy"] = clamp(needs.get("autonomy", 0.0) + 0.012 * hours * restless * weight(g, "independence"))
    needs["novelty"] = clamp(needs.get("novelty", 0.0) + 0.020 * hours * (0.5 + g.t("curiosity")))


def on_outcome(needs: dict, g: Genome, *, ok: bool, expected: float, novelty: float, repeated: int,
               self_initiated: bool, blocked: bool) -> None:
    """做了一件事之后，缺口怎么变。

    expected：做之前框架对这类事的预感（0…1）；novelty：这件事和记忆有多不像；
    repeated：最近做同一类事的次数；self_initiated：是不是它自己起意的事；blocked：是不是被拦下或收回。
    """
    restless = 1.5 - g.t("patience")
    curious = 0.5 + g.t("curiosity")
    c, a, n = needs.get("competence", 0.0), needs.get("autonomy", 0.0), needs.get("novelty", 0.0)
    if ok:
        c -= 0.05 + 0.5 * (1.0 - clamp(expected))  # 做成一件原本没把握的事，缺口小得多
    else:
        c += 0.08 * restless * (0.5 + clamp(expected)) * weight(g, "ambition")
    if blocked:
        a += 0.25 * weight(g, "independence")
    if self_initiated:
        a -= 0.3 if ok else 0.1
    if novelty > 0.5:
        n -= 0.5 * clamp(novelty)
    n += 0.03 * max(0, repeated) * curious
    needs["competence"], needs["autonomy"], needs["novelty"] = clamp(c), clamp(a), clamp(n)


def impulses(needs: dict, g: Genome, absorbed: float = 0.0, anger: float = 0.0) -> list[Impulse]:
    """够大的缺口变成冲动，按强度从大到小。文字是感觉，不带数字。

    缺口是身体的事，冲动是它感觉到的：投入的时候（absorbed > 0）感觉不到那么累，“想歇”最多减半；
    被磨着的时候（absorbed < 0）更容易觉得累。憋着一口气的时候（anger），“想按自己的意思来”更响。"""
    out = []
    for name in NEEDS:
        gap = felt = clamp(float(needs.get(name, 0.0)))
        if name == "rest":
            felt = clamp(gap * clamp(1.0 - 0.5 * absorbed, 0.5, 1.5))
        elif name == "autonomy":
            felt = clamp(gap * (1.0 + 0.3 * clamp(anger)))
        if felt < IMPULSE_AT:
            continue
        strength = felt
        if name == "survival" and gap >= 0.6 and g.t("desperation") < -0.3:
            strength = clamp(gap * 1.25)  # 被逼急了只盯着眼前的那种：这个声音更响
        mild, strong = _TEXT[name]
        out.append(Impulse(name, strength, strong if felt >= 0.7 else mild))
    return sorted(out, key=lambda i: i.strength, reverse=True)
