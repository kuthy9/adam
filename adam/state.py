"""共享状态：身体和情绪。所有模块都从这里读、往这里写。v2 里钱在钱包里，不在身体里。"""

from __future__ import annotations

from dataclasses import asdict, dataclass


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class Body:
    health: float = 1.0
    age: int = 0             # 活过的回合数
    sleepiness: float = 0.0
    awake_ticks: int = 0


@dataclass
class Emotion:
    anxiety: float = 0.3
    joy: float = 0.5
    boredom: float = 0.2
    curiosity: float = 0.6

    def clamp(self) -> None:
        for k in ("anxiety", "joy", "boredom", "curiosity"):
            setattr(self, k, clamp(getattr(self, k)))

    def valence(self) -> float:
        """心情的正负：-1 很糟 … 1 很好。"""
        return clamp(self.joy - self.anxiety, -1.0, 1.0)


@dataclass
class SharedState:
    body: Body
    emotion: Emotion

    def to_dict(self) -> dict:
        return {"body": asdict(self.body), "emotion": asdict(self.emotion)}

    @classmethod
    def from_dict(cls, d: dict) -> "SharedState":
        body = {k: v for k, v in d["body"].items() if k in Body.__dataclass_fields__}
        return cls(Body(**body), Emotion(**d["emotion"]))


# ---------------------------------------------------------------- v3
NEEDS = ("survival", "rest", "competence", "autonomy", "novelty")


@dataclass
class Vitals:
    health: float = 1.0
    age: int = 0                 # 活过的念头数
    sleep_pressure: float = 0.0  # 醒着攒下的困：醒 16 小时攒满，睡 8 小时清空
    overtime_h: float = 0.0      # 困意满了以后又硬撑了多少小时


@dataclass
class Affect:
    valence: float = 0.1   # 心情好坏：-1 很糟 … 1 很好
    arousal: float = 0.3   # 唤起高低：0 昏沉 … 1 绷紧
    strain: float = 0.0    # 长期紧张攒下的损耗
    word: str = ""         # 最近一次评价给出的感觉词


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
