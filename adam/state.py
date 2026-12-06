"""框架里的“它”的身体部分：生命体征、情感底色、五个需要的缺口。钱在钱包里，不在这里。"""

from __future__ import annotations

from dataclasses import asdict, dataclass


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


NEEDS = ("survival", "rest", "competence", "autonomy", "novelty")


@dataclass
class Vitals:
    health: float = 1.0
    age: int = 0                 # 活过的念头数
    sleep_pressure: float = 0.0  # 醒着攒下的困：醒 22 小时攒满，睡 11 小时清空（这条命自己的身体，出生时定下）
    overtime_h: float = 0.0      # 困意满了以后又硬撑了多少小时


@dataclass
class Affect:
    valence: float = 0.1   # 心情好坏：-1 很糟 … 1 很好
    arousal: float = 0.3   # 唤起高低：0 昏沉 … 1 绷紧
    strain: float = 0.0    # 长期紧张攒下的损耗
    word: str = ""         # 最近一次评价给出的感觉词
    felt: float = 0.0      # 这种滋味现在有多强；大约一小时退掉一半，退到感觉不到就没有感觉词了
    absorbed: float = 0.0  # 此刻有多投入：做带劲的事为正，被没劲又不得不做的事磨着为负；也会自己退


@dataclass
class Inner:
    """框架里的“它”的身体部分：生命体征、情感底色、五个需要的缺口。"""
    vitals: Vitals
    affect: Affect
    needs: dict

    @classmethod
    def fresh(cls, genome) -> "Inner":
        base = genome.emotion_baseline
        valence = clamp(float(base.get("joy", 0.5)) - float(base.get("anxiety", 0.3)), -1.0, 1.0)
        return cls(Vitals(), Affect(valence=valence), {n: 0.0 for n in NEEDS})

    def to_dict(self) -> dict:
        return {"vitals": asdict(self.vitals), "affect": asdict(self.affect), "needs": dict(self.needs)}

    @classmethod
    def from_dict(cls, d: dict) -> "Inner":
        v = {k: x for k, x in (d.get("vitals") or {}).items() if k in Vitals.__dataclass_fields__}
        a = {k: x for k, x in (d.get("affect") or {}).items() if k in Affect.__dataclass_fields__}
        needs = {n: clamp(float((d.get("needs") or {}).get(n, 0.0))) for n in NEEDS}
        return cls(Vitals(**v), Affect(**a), needs)
