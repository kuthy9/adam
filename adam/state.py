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
