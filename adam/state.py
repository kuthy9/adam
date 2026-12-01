"""共享状态：身体和情绪。所有模块都从这里读、往这里写。"""

from __future__ import annotations

from dataclasses import asdict, dataclass


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class Body:
    energy: float
    reserve: float           # 临终能量，平时不能动用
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

    def describe(self) -> str:
        b, e = self.body, self.emotion
        hunger = "你很饿，" if b.energy < 25 else ("你有点饿，" if b.energy < 50 else "")
        tired = "你很困。" if b.sleepiness > 0.8 else ("你有点累。" if b.sleepiness > 0.5 else "")
        return (f"{hunger}{tired}能量 {b.energy:.1f}；健康 {b.health:.2f}；"
                f"已经活了 {b.age} 个回合；睡意 {b.sleepiness:.2f}。"
                f"情绪：焦虑 {e.anxiety:.2f}，愉悦 {e.joy:.2f}，无聊 {e.boredom:.2f}，好奇 {e.curiosity:.2f}。")

    def to_dict(self) -> dict:
        return {"body": asdict(self.body), "emotion": asdict(self.emotion)}

    @classmethod
    def from_dict(cls, d: dict) -> "SharedState":
        return cls(Body(**d["body"]), Emotion(**d["emotion"]))
